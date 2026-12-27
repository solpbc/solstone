#!/bin/sh
# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 sol pbc

# Closed-vocabulary privileged package helper for Solstone platform installer.
# Invoked via sudo -n by the non-root installer when package-route mutation is required.
# Never accepts a caller-selected verifier executable path; never allows test flags under uid 0.

set -efu
umask 077

# Replaced with ALLOW_TEST_FLAGS=0 in production embedded builds.
ALLOW_TEST_FLAGS=1

HELPER_UID=$(PATH="/usr/sbin:/usr/bin:/sbin:/bin" id -u 2>/dev/null || echo 0)
if [ "$HELPER_UID" -eq 0 ]; then
    PATH="/usr/sbin:/usr/bin:/sbin:/bin"
    export PATH
fi

# Upper bound for package copy arithmetic (16 GiB) to avoid 64-bit overflow.
MAX_PACKAGE_BYTES=17179869184

# Default production paths (immutable under uid 0 or ALLOW_TEST_FLAGS=0).
LOCK_DIR="/run/lock/solstone-platform"
ETC_ROOT="/etc"
STAGE_DIR="/var/cache/solstone/pkg-stage"
FAKE_PKG_DB=""
FAKE_ROOT=""
FAKE_JOURNAL_LAUNCHER=""

forbid_test_flag() {
    echo "ERROR:test-flags-forbidden"
    exit 1
}

require_flag_value() {
    if [ "$1" -lt 2 ]; then
        echo "ERROR:unknown-flag:$2" >&2
        exit 1
    fi
}

while [ $# -gt 0 ]; do
    case "$1" in
        --lock-dir)
            if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ]; then forbid_test_flag; fi
            require_flag_value "$#" "$1"
            LOCK_DIR="$2"
            shift 2
            ;;
        --etc-root)
            if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ]; then forbid_test_flag; fi
            require_flag_value "$#" "$1"
            ETC_ROOT="$2"
            shift 2
            ;;
        --stage-dir)
            if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ]; then forbid_test_flag; fi
            require_flag_value "$#" "$1"
            STAGE_DIR="$2"
            shift 2
            ;;
        --fake-pkg-db)
            if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ]; then forbid_test_flag; fi
            require_flag_value "$#" "$1"
            FAKE_PKG_DB="$2"
            shift 2
            ;;
        --fake-root)
            if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ]; then forbid_test_flag; fi
            require_flag_value "$#" "$1"
            FAKE_ROOT="$2"
            shift 2
            ;;
        --fake-journal-launcher)
            if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ]; then forbid_test_flag; fi
            require_flag_value "$#" "$1"
            FAKE_JOURNAL_LAUNCHER="$2"
            shift 2
            ;;
        *)
            echo "ERROR:unknown-flag:$1" >&2
            exit 1
            ;;
    esac
done

RECEIPT_FILE="${ETC_ROOT}/solstone/install.conf"
ACTIVE_APPLY_SLOT=""

remove_slot_files() {
    rsf_slot="$1"
    case "$rsf_slot" in
        pkg.[A-Za-z0-9._-]*) ;;
        *) return 0 ;;
    esac
    case "$rsf_slot" in
        */*|*..*) return 0 ;;
    esac
    rsf_dir="${STAGE_DIR}/${rsf_slot}"
    rsf_plan="${STAGE_DIR}/.meta/${rsf_slot}.plan"
    if [ -L "$rsf_dir" ]; then
        rm -f "$rsf_dir" 2>/dev/null || true
    elif [ -e "$rsf_dir" ]; then
        rm -rf "$rsf_dir" 2>/dev/null || true
    fi
    rm -f "$rsf_plan" 2>/dev/null || true
}

cleanup_apply_slot() {
    if [ -n "${ACTIVE_APPLY_SLOT:-}" ]; then
        cas_slot="$ACTIVE_APPLY_SLOT"
        ACTIVE_APPLY_SLOT=""
        remove_slot_files "$cas_slot"
    fi
}

trap cleanup_apply_slot EXIT

# Sanitization helpers: reject metacharacters, escapes, traversal.
validate_name() {
    name="$1"
    case "$name" in
        *[!A-Za-z0-9._-]*)
            echo "ERROR:invalid-package-name" >&2
            exit 1
            ;;
        "")
            echo "ERROR:empty-package-name" >&2
            exit 1
            ;;
    esac
}

validate_path() {
    target_path="$1"
    case "$target_path" in
        /*) ;;
        *)
            echo "ERROR:path-not-absolute" >&2
            exit 1
            ;;
    esac
    case "$target_path" in
        *..*|*\;*|*\&*|*\|*|*\`*|*\$*|*\(*|*\)*|*\<*|*\>*|*\\*)
            echo "ERROR:path-unsafe" >&2
            exit 1
            ;;
    esac
}

is_valid_sha256() {
    [ "${#1}" -eq 64 ] || return 1
    case "$1" in
        *[!0123456789abcdef]*) return 1 ;;
    esac
    return 0
}

is_valid_pkg_bytes() {
    case "$1" in
        ''|0|0*|*[!0123456789]*) return 1 ;;
    esac
    [ "${#1}" -le 11 ] || return 1
    [ "$1" -le "$MAX_PACKAGE_BYTES" ] || return 1
    return 0
}

is_valid_pid() {
    case "$1" in
        ''|0|0*|*[!0123456789]*) return 1 ;;
    esac
    [ "${#1}" -le 10 ] || return 1
    return 0
}

is_valid_pkg_basename() {
    ivb_type="$1"
    ivb_base="$2"
    case "$ivb_base" in
        ''|.*|*[!A-Za-z0-9._-]*) return 1 ;;
    esac
    case "${ivb_type}:${ivb_base}" in
        deb:*.deb|rpm:*.rpm) return 0 ;;
        *) return 1 ;;
    esac
}

current_boot_id() {
    if [ -r /proc/sys/kernel/random/boot_id ]; then
        awk 'NR == 1 { gsub(/[[:space:]]+/, "", $0); if ($0 != "") print $0 }' /proc/sys/kernel/random/boot_id 2>/dev/null || true
    fi
}

# Read a field from /proc/<pid>/stat after the final ')'.
# Remainder field $1 is state (kernel #3), $2 is ppid (#4), $20 is starttime (#22).
proc_stat_after_comm() {
    psac_pid="$1"
    psac_field="$2"
    [ -r "/proc/${psac_pid}/stat" ] || return 1
    awk -v idx="$psac_field" '
        {
            raw = raw (NR > 1 ? "\n" : "") $0
        }
        END {
            last = 0
            for (i = length(raw); i >= 1; i--) {
                if (substr(raw, i, 1) == ")") {
                    last = i
                    break
                }
            }
            if (last == 0) exit 1
            rest = substr(raw, last + 1)
            sub(/^[[:space:]]+/, "", rest)
            n = split(rest, f, /[[:space:]]+/)
            if (idx < 1 || idx > n || f[idx] == "") exit 1
            print f[idx]
        }
    ' "/proc/${psac_pid}/stat" 2>/dev/null
}

caller_pid_is_ancestor() {
    cpia_wanted="$1"
    is_valid_pid "$cpia_wanted" || return 1
    cpia_cur="$$"
    cpia_hops=0
    while [ "$cpia_hops" -lt 64 ]; do
        if [ "$cpia_cur" = "$cpia_wanted" ]; then
            return 0
        fi
        [ "$cpia_cur" -gt 1 ] || return 1
        cpia_next=$(proc_stat_after_comm "$cpia_cur" 2) || return 1
        is_valid_pid "$cpia_next" || return 1
        [ "$cpia_next" != "$cpia_cur" ] || return 1
        cpia_cur="$cpia_next"
        cpia_hops=$((cpia_hops + 1))
    done
    return 1
}

acquire_lock() {
    if [ -L "$LOCK_DIR" ]; then
        echo "ERROR:lock-dir-symlink"
        exit 1
    fi
    mkdir -p "$LOCK_DIR"
    chmod 0755 "$LOCK_DIR" 2>/dev/null || true
    LOCK_FILE="${LOCK_DIR}/lock"
    if [ -L "$LOCK_FILE" ]; then
        echo "ERROR:lock-file-symlink"
        exit 1
    fi
    exec 9>>"$LOCK_FILE"
    if command -v flock >/dev/null 2>&1; then
        if ! flock -n 9; then
            echo "ERROR:package-locked"
            exit 1
        fi
    fi
}

check_dir_owner_and_mode() {
    cdom_path="$1"
    cdom_expected_uid="$2"
    cdom_require_exec="$3"
    [ ! -L "$cdom_path" ] && [ -d "$cdom_path" ] || return 1
    cdom_info=$(stat -c '%u %a' "$cdom_path" 2>/dev/null) || return 1
    # shellcheck disable=SC2086
    set -- $cdom_info
    [ $# -eq 2 ] || return 1
    [ "$1" = "$cdom_expected_uid" ] || return 1
    case "$2" in ''|*[!0-7]*) return 1 ;; esac
    cdom_oct="0${2}"
    [ $(( cdom_oct & 0022 )) -eq 0 ] || return 1
    if [ "$cdom_require_exec" -eq 1 ]; then
        [ $(( cdom_oct & 0001 )) -ne 0 ] || return 1
    fi
    return 0
}

ensure_stage_dir() {
    if [ "$HELPER_UID" -eq 0 ]; then
        for esd_parent in /var /var/cache; do
            if ! check_dir_owner_and_mode "$esd_parent" 0 1; then
                echo "ERROR:stage-dir-invalid"
                return 1
            fi
        done
        for esd_leaf in /var/cache/solstone /var/cache/solstone/pkg-stage; do
            if [ -L "$esd_leaf" ]; then
                echo "ERROR:stage-dir-invalid"
                return 1
            fi
            if [ ! -e "$esd_leaf" ]; then
                if ! mkdir "$esd_leaf" || ! chmod 0711 "$esd_leaf"; then
                    echo "ERROR:stage-dir-invalid"
                    return 1
                fi
            elif ! check_dir_owner_and_mode "$esd_leaf" 0 0 || ! chmod 0711 "$esd_leaf"; then
                echo "ERROR:stage-dir-invalid"
                return 1
            fi
        done
    else
        validate_path "$STAGE_DIR"
        if [ -L "$STAGE_DIR" ]; then
            echo "ERROR:stage-dir-invalid"
            return 1
        fi
        if ! mkdir -p "$STAGE_DIR" || ! chmod 0700 "$STAGE_DIR"; then
            echo "ERROR:stage-dir-invalid"
            return 1
        fi
        if ! check_dir_owner_and_mode "$STAGE_DIR" "$HELPER_UID" 0; then
            echo "ERROR:stage-dir-invalid"
            return 1
        fi
    fi
    META_DIR="${STAGE_DIR}/.meta"
    if [ -L "$META_DIR" ]; then
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    if [ ! -e "$META_DIR" ]; then
        if ! mkdir "$META_DIR"; then
            echo "ERROR:stage-dir-invalid"
            return 1
        fi
    fi
    if ! check_dir_owner_and_mode "$META_DIR" "$HELPER_UID" 0 || ! chmod 0700 "$META_DIR"; then
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    return 0
}

parse_staged_slot_path() {
    pssp_path="$1"
    validate_path "$pssp_path"
    case "$pssp_path" in
        "${STAGE_DIR}/"*) ;;
        *) return 1 ;;
    esac
    pssp_rel="${pssp_path#"${STAGE_DIR}/"}"
    pssp_slot="${pssp_rel%%/*}"
    pssp_fname="${pssp_rel#*/}"
    [ "$pssp_slot" != "$pssp_rel" ] || return 1
    case "$pssp_fname" in
        */*|''|.*|*[!A-Za-z0-9._-]*) return 1 ;;
    esac
    case "$pssp_slot" in
        pkg.[A-Za-z0-9._-]*) ;;
        *) return 1 ;;
    esac
    case "$pssp_slot" in
        *..*) return 1 ;;
    esac
    PARSED_SLOT="$pssp_slot"
    PARSED_SLOT_DIR="${STAGE_DIR}/${pssp_slot}"
    PARSED_PLAN="${STAGE_DIR}/.meta/${pssp_slot}.plan"
    PARSED_FNAME="$pssp_fname"
    return 0
}

plan_file_get() {
    pfg_file="$1"
    pfg_key="$2"
    awk -F '=' -v k="$pfg_key" '
        $1 == k {
            val = substr($0, length(k) + 2)
            print val
            found = 1
            exit 0
        }
        END { if (!found) exit 1 }
    ' "$pfg_file" 2>/dev/null
}

read_plan_record() {
    rpr_file="$1"
    [ ! -L "$rpr_file" ] && [ -f "$rpr_file" ] || return 1
    rpr_stat=$(stat -c '%u %h %a' "$rpr_file" 2>/dev/null) || return 1
    # shellcheck disable=SC2086
    set -- $rpr_stat
    [ $# -eq 3 ] && [ "$1" = "$HELPER_UID" ] && [ "$2" -eq 1 ] && [ "$3" = "600" ] || return 1
    PLAN_TYPE=$(plan_file_get "$rpr_file" type) || return 1
    PLAN_MANAGER=$(plan_file_get "$rpr_file" manager) || return 1
    PLAN_ACTION=$(plan_file_get "$rpr_file" action) || return 1
    PLAN_EXTRA=$(plan_file_get "$rpr_file" extra) || return 1
    PLAN_STAGED_PATH=$(plan_file_get "$rpr_file" staged_path) || return 1
    PLAN_SHA256=$(plan_file_get "$rpr_file" sha256) || return 1
    PLAN_BYTES=$(plan_file_get "$rpr_file" bytes) || return 1
    PLAN_PKG_NAME=$(plan_file_get "$rpr_file" pkg_name) || return 1
    PLAN_PKG_VERSION=$(plan_file_get "$rpr_file" pkg_version) || return 1
    PLAN_PKG_ARCH=$(plan_file_get "$rpr_file" pkg_arch) || return 1
    PLAN_DEV=$(plan_file_get "$rpr_file" dev) || return 1
    PLAN_INODE=$(plan_file_get "$rpr_file" inode) || return 1
    PLAN_BOOT_ID=$(plan_file_get "$rpr_file" boot_id) || return 1
    PLAN_OWNER_PID=$(plan_file_get "$rpr_file" owner_pid) || return 1
    PLAN_OWNER_START=$(plan_file_get "$rpr_file" owner_starttime) || return 1
    is_valid_sha256 "$PLAN_SHA256" || return 1
    is_valid_pkg_bytes "$PLAN_BYTES" || return 1
    is_valid_pid "$PLAN_OWNER_PID" || return 1
    case "$PLAN_OWNER_START" in ''|*[!0-9]*) return 1 ;; esac
    case "$PLAN_DEV:$PLAN_INODE" in *[!0-9:]*) return 1 ;; esac
    [ -n "$PLAN_DEV" ] && [ -n "$PLAN_INODE" ] && [ -n "$PLAN_BOOT_ID" ] || return 1
    return 0
}

slot_owner_is_live() {
    soil_plan="$1"
    read_plan_record "$soil_plan" || return 1
    soil_boot=$(current_boot_id)
    [ -n "$soil_boot" ] && [ "$PLAN_BOOT_ID" = "$soil_boot" ] || return 1
    soil_state=$(proc_stat_after_comm "$PLAN_OWNER_PID" 1) || return 1
    [ "$soil_state" != "Z" ] || return 1
    soil_start=$(proc_stat_after_comm "$PLAN_OWNER_PID" 20) || return 1
    [ "$soil_start" = "$PLAN_OWNER_START" ] || return 1
    return 0
}

sweep_stage_slots() {
    sss_caller_pid="$1"
    LIVE_FOREIGN_SLOT=0
    if ! caller_pid_is_ancestor "$sss_caller_pid"; then
        echo "ERROR:package-locked"
        return 1
    fi
    sss_caller_start=$(proc_stat_after_comm "$sss_caller_pid" 20) || {
        echo "ERROR:stage-owner-invalid"
        return 1
    }
    case "$sss_caller_start" in
        ''|*[!0-9]*)
            echo "ERROR:stage-owner-invalid"
            return 1
            ;;
    esac
    ensure_stage_dir || return 1

    set +f
    for sss_entry in "${STAGE_DIR}"/pkg.*; do
        if [ ! -e "$sss_entry" ] && [ ! -L "$sss_entry" ]; then
            continue
        fi
        sss_slot="${sss_entry##*/}"
        if [ -L "$sss_entry" ]; then
            set -f
            remove_slot_files "$sss_slot"
            set +f
            continue
        fi
        sss_plan="${STAGE_DIR}/.meta/${sss_slot}.plan"
        set -f
        if slot_owner_is_live "$sss_plan"; then
            if [ "$PLAN_OWNER_PID" = "$sss_caller_pid" ] && [ "$PLAN_OWNER_START" = "$sss_caller_start" ]; then
                remove_slot_files "$sss_slot"
            else
                LIVE_FOREIGN_SLOT=1
            fi
        else
            remove_slot_files "$sss_slot"
        fi
        set +f
    done
    for sss_plan in "${STAGE_DIR}/.meta"/pkg.*.plan; do
        if [ ! -e "$sss_plan" ] && [ ! -L "$sss_plan" ]; then
            continue
        fi
        sss_base="${sss_plan##*/}"
        sss_slot="${sss_base%.plan}"
        if [ -L "$sss_plan" ] || [ ! -d "${STAGE_DIR}/${sss_slot}" ]; then
            rm -f "$sss_plan" 2>/dev/null || true
            continue
        fi
        set -f
        if ! slot_owner_is_live "$sss_plan"; then
            remove_slot_files "$sss_slot"
        fi
        set +f
    done
    set -f
    return 0
}

handle_sweep_pkg_stage() {
    sweep_stage_slots "$1" || return 1
    echo "OK"
}

handle_clean_pkg_stage() {
    hcps_path="$1"
    hcps_caller_pid="$2"
    if ! caller_pid_is_ancestor "$hcps_caller_pid"; then
        echo "ERROR:package-locked"
        return 1
    fi
    hcps_caller_start=$(proc_stat_after_comm "$hcps_caller_pid" 20) || {
        echo "ERROR:stage-owner-invalid"
        return 1
    }
    ensure_stage_dir || return 1
    if ! parse_staged_slot_path "$hcps_path"; then
        echo "ERROR:stale-plan"
        return 1
    fi
    if slot_owner_is_live "$PARSED_PLAN"; then
        if [ "$PLAN_OWNER_PID" != "$hcps_caller_pid" ] || [ "$PLAN_OWNER_START" != "$hcps_caller_start" ]; then
            echo "ERROR:package-locked"
            return 1
        fi
    fi
    remove_slot_files "$PARSED_SLOT"
    echo "OK"
}

handle_query_pkg() {
    pkg_type="$1"
    pkg_name="$2"
    validate_name "$pkg_name"

    if [ "$ALLOW_TEST_FLAGS" -eq 1 ] && [ "$HELPER_UID" -ne 0 ] && [ -n "$FAKE_PKG_DB" ] && [ -d "$FAKE_PKG_DB" ]; then
        db_file="${FAKE_PKG_DB}/${pkg_type}/${pkg_name}"
        if [ -f "$db_file" ]; then
            if ! awk '
                NR == 1 && NF == 4 && ($1 == "INSTALLED" || $1 == "UNCONFIGURED") && $2 ~ /^[A-Za-z0-9._-]+$/ && $3 ~ /^[^[:space:]]+$/ && $4 ~ /^[A-Za-z0-9._-]+$/ { valid = 1; next }
                { invalid = 1 }
                END { exit !(valid && !invalid) }
            ' "$db_file"; then
                echo "ERROR:query-malformed"
                return 1
            fi
            cat "$db_file"
            return 0
        fi
        echo "ABSENT"
        return 0
    fi

    if [ "$pkg_type" = "deb" ]; then
        if ! command -v dpkg-query >/dev/null 2>&1; then
            echo "ERROR:query-unavailable"
            return 1
        fi
        if query_raw=$(dpkg-query -W -f='${Status}\t${Package}\t${Version}\t${Architecture}\n' "$pkg_name" 2>/dev/null); then
            :
        else
            query_status=$?
            if [ "$query_status" -eq 1 ]; then
                echo "ABSENT"
                return 0
            fi
            echo "ERROR:query-failed"
            return 1
        fi
        if ! query_out=$(printf '%s\n' "$query_raw" | awk -F '\t' -v wanted="$pkg_name" '
            NR != 1 || NF != 4 { bad = 1; next }
            $2 != wanted || $3 == "" || $4 !~ /^[A-Za-z0-9._-]+$/ { bad = 1; next }
            $1 == "install ok installed" { print "INSTALLED " $2 " " $3 " " $4; seen = 1; next }
            $1 == "install ok unpacked" || $1 == "install ok half-configured" || $1 == "install ok triggers-awaited" || $1 == "install ok triggers-pending" { print "UNCONFIGURED " $2 " " $3 " " $4; seen = 1; next }
            $1 == "deinstall ok config-files" { print "CONFIG_FILES " $2 " " $3 " " $4; seen = 1; next }
            { bad = 1 }
            END { exit !(seen && !bad) }
        '); then
            echo "ERROR:query-malformed"
            return 1
        fi
        printf '%s\n' "$query_out"
    elif [ "$pkg_type" = "rpm" ]; then
        if ! command -v rpm >/dev/null 2>&1; then
            echo "ERROR:query-unavailable"
            return 1
        fi
        if query_raw=$(rpm -q --queryformat '%{NAME}\t%{VERSION}-%{RELEASE}\t%{ARCH}\n' "$pkg_name" 2>/dev/null); then
            :
        else
            query_status=$?
            if [ "$query_status" -eq 1 ]; then
                echo "ABSENT"
                return 0
            fi
            echo "ERROR:query-failed"
            return 1
        fi
        if ! query_out=$(printf '%s\n' "$query_raw" | awk -F '\t' -v wanted="$pkg_name" '
            NR != 1 || NF != 3 { bad = 1; next }
            $1 != wanted || $2 == "" || $3 !~ /^[A-Za-z0-9._-]+$/ { bad = 1; next }
            { print "INSTALLED " $1 " " $2 " " $3; seen = 1 }
            END { exit !(seen && !bad) }
        '); then
            echo "ERROR:query-malformed"
            return 1
        fi
        printf '%s\n' "$query_out"
    else
        echo "ERROR:unsupported-pkg-type"
        return 1
    fi
}

parse_archive_identity() {
    # Package placeholders belong to dpkg-deb, not the shell.
    # shellcheck disable=SC2016
    case "$1" in
        deb) dpkg-deb --show --showformat='${Package} ${Version} ${Architecture}\n' "$2" ;;
        rpm) rpm -qp --queryformat '%{NAME} %{VERSION}-%{RELEASE} %{ARCH}\n' "$2" ;;
        *) return 1 ;;
    esac
}

resolve_manager_name() {
    case "$1" in
        deb) printf 'apt-get\n' ;;
        rpm)
            if command -v zypper >/dev/null 2>&1 && ! command -v dnf >/dev/null 2>&1; then
                printf 'zypper\n'
            else
                printf 'dnf\n'
            fi
            ;;
        *) return 1 ;;
    esac
}

resolve_rpm_action() {
    pkg_name="$1"
    target_identity="$2"
    if ! existing_identity=$(handle_query_pkg rpm "$pkg_name"); then
        if [ -n "$existing_identity" ]; then
            printf '%s\n' "$existing_identity"
        else
            echo "ERROR:query-failed"
        fi
        return 1
    fi
    if [ "$existing_identity" = "$target_identity" ]; then
        RESOLVED_ACTION="reinstall"
    else
        RESOLVED_ACTION="install"
    fi
    return 0
}

# A new system has no package index yet, and apt then leaves out recommended
# packages without saying so. An old index still helps when a source doesn't
# answer, so neither a failure nor a long wait is a reason to stop.
refresh_package_index() {
    [ "$1" = deb ] || return 0
    timeout 180 apt-get update >&2 || echo "solstone-pkg-helper: apt-get update did not finish" >&2
}

package_manager_command() {
    pmc_mode="$1"
    pmc_type="$2"
    pmc_action="$3"
    pmc_path="$4"
    pmc_extra="${5:-}"
    case "$pmc_type" in
        deb)
            if [ "$pmc_action" != "reinstall" ]; then
                echo "ERROR:plan-invalid"
                return 1
            fi
            if [ "$pmc_extra" = "no-weak-deps" ]; then
                set -- apt-get install -y --reinstall --no-remove --no-install-recommends "$pmc_path"
            else
                set -- apt-get install -y --reinstall --no-remove "$pmc_path"
            fi
            if [ "$pmc_mode" = "plan" ]; then
                # The refresh runs before the last check of the package.
                printf 'apt-get update; DEBIAN_FRONTEND=noninteractive'
                for arg in "$@"; do
                    printf ' %s' "$arg"
                done
                printf '\n'
                return 0
            elif [ "$pmc_mode" = "exec" ]; then
                DEBIAN_FRONTEND=noninteractive "$@" >&2
                return $?
            fi
            ;;
        rpm)
            case "$pmc_action" in
                install|reinstall) ;;
                *)
                    echo "ERROR:plan-invalid"
                    return 1
                    ;;
            esac
            if command -v zypper >/dev/null 2>&1 && ! command -v dnf >/dev/null 2>&1; then
                # Only the individually verified local RPM is unsigned.
                # Dependencies still use the repository's signature policy.
                set -- zypper --non-interactive install --allow-unsigned-rpm
                if [ "$pmc_extra" = no-weak-deps ]; then set -- "$@" --no-recommends; else set -- "$@" --recommends; fi
                [ "$pmc_action" != reinstall ] || set -- "$@" --force
                set -- "$@" "$pmc_path"
            elif [ "$pmc_extra" = "no-weak-deps" ]; then
                set -- dnf -y --setopt=localpkg_gpgcheck=False --setopt=install_weak_deps=False "$pmc_action" "$pmc_path"
            else
                set -- dnf -y --setopt=localpkg_gpgcheck=False "$pmc_action" "$pmc_path"
            fi
            if [ "$pmc_mode" = "plan" ]; then
                first=1
                for arg in "$@"; do
                    if [ $first -eq 1 ]; then
                        printf '%s' "$arg"
                        first=0
                    else
                        printf ' %s' "$arg"
                    fi
                done
                printf '\n'
                return 0
            elif [ "$pmc_mode" = "exec" ]; then
                "$@" >&2
                return $?
            fi
            ;;
        *)
            echo "ERROR:plan-invalid"
            return 1
            ;;
    esac
}

stage_package_slot() {
    sps_type="$1"
    sps_src="$2"
    sps_sha="$3"
    sps_bytes="$4"
    sps_caller_pid="$5"
    sps_extra="${6:-}"
    case "$sps_type" in
        deb|rpm) ;;
        *)
            echo "ERROR:unsupported-pkg-type"
            return 1
            ;;
    esac
    validate_path "$sps_src"
    if ! is_valid_sha256 "$sps_sha" || ! is_valid_pkg_bytes "$sps_bytes"; then
        echo "ERROR:plan-invalid"
        return 1
    fi
    sps_base="${sps_src##*/}"
    if ! is_valid_pkg_basename "$sps_type" "$sps_base"; then
        echo "ERROR:archive-missing ${sps_base}"
        return 1
    fi
    if [ -L "$sps_src" ] || [ -p "$sps_src" ] || [ ! -f "$sps_src" ]; then
        echo "ERROR:archive-missing ${sps_base}"
        return 1
    fi
    sps_boot=$(current_boot_id)
    if [ -z "$sps_boot" ]; then
        echo "ERROR:stage-owner-invalid"
        return 1
    fi
    sweep_stage_slots "$sps_caller_pid" || return 1
    if [ "$LIVE_FOREIGN_SLOT" -eq 1 ]; then
        echo "ERROR:package-locked"
        return 1
    fi
    sps_owner_start=$(proc_stat_after_comm "$sps_caller_pid" 20) || {
        echo "ERROR:stage-owner-invalid"
        return 1
    }
    case "$sps_owner_start" in
        ''|*[!0-9]*)
            echo "ERROR:stage-owner-invalid"
            return 1
            ;;
    esac

    if ! sps_slot_dir=$(mktemp -d "${STAGE_DIR}/pkg.XXXXXXXXXX" 2>/dev/null); then
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    sps_slot="${sps_slot_dir##*/}"
    if ! chmod 0700 "$sps_slot_dir"; then
        remove_slot_files "$sps_slot"
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    sps_staged="${sps_slot_dir}/${sps_base}"
    sps_blocks=$(( (sps_bytes + 1048576) / 1048576 ))
    if ! dd if="$sps_src" of="$sps_staged" bs=1048576 count="$sps_blocks" iflag=nonblock,nofollow,fullblock status=none 2>/dev/null; then
        remove_slot_files "$sps_slot"
        echo "ERROR:archive-missing ${sps_base}"
        return 1
    fi
    if ! chmod 0600 "$sps_staged"; then
        remove_slot_files "$sps_slot"
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    if [ -L "$sps_staged" ] || [ ! -f "$sps_staged" ]; then
        remove_slot_files "$sps_slot"
        echo "ERROR:archive-missing ${sps_base}"
        return 1
    fi
    if ! sps_stat=$(stat -c '%u %h %a %d %i %s' "$sps_staged" 2>/dev/null); then
        remove_slot_files "$sps_slot"
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    # shellcheck disable=SC2086
    set -- $sps_stat
    if [ $# -ne 6 ] || [ "$1" != "$HELPER_UID" ] || [ "$2" -ne 1 ] || [ "$3" != "600" ]; then
        remove_slot_files "$sps_slot"
        echo "ERROR:stage-dir-invalid"
        return 1
    fi
    sps_dev="$4"
    sps_inode="$5"
    sps_actual_bytes="$6"
    if [ "$sps_actual_bytes" != "$sps_bytes" ]; then
        remove_slot_files "$sps_slot"
        echo "ERROR:digest-mismatch"
        return 1
    fi
    if ! sps_actual_sha=$(sha256sum -- "$sps_staged" 2>/dev/null | awk 'NR == 1 { print $1 }') \
        || [ "$sps_actual_sha" != "$sps_sha" ]; then
        remove_slot_files "$sps_slot"
        echo "ERROR:digest-mismatch"
        return 1
    fi
    if ! sps_identity=$(parse_archive_identity "$sps_type" "$sps_staged" 2>/dev/null); then
        remove_slot_files "$sps_slot"
        echo "ERROR:archive-unparseable ${sps_base}"
        return 1
    fi
    # shellcheck disable=SC2086
    set -- $sps_identity
    if [ $# -ne 3 ]; then
        remove_slot_files "$sps_slot"
        echo "ERROR:archive-unparseable ${sps_base}"
        return 1
    fi
    PKG_ARCHIVE_NAME="$1"
    PKG_ARCHIVE_VERSION="$2"
    PKG_ARCHIVE_ARCH="$3"
    validate_name "$PKG_ARCHIVE_NAME"

    if ! sps_manager=$(resolve_manager_name "$sps_type"); then
        remove_slot_files "$sps_slot"
        echo "ERROR:unsupported-pkg-type"
        return 1
    fi
    case "$sps_type" in
        deb) sps_action="reinstall" ;;
        rpm)
            if ! resolve_rpm_action "$PKG_ARCHIVE_NAME" "INSTALLED $PKG_ARCHIVE_NAME $PKG_ARCHIVE_VERSION $PKG_ARCHIVE_ARCH"; then
                remove_slot_files "$sps_slot"
                return 1
            fi
            sps_action="$RESOLVED_ACTION"
            ;;
    esac

    sps_plan_tmp="${STAGE_DIR}/.meta/${sps_slot}.plan.tmp.$$"
    sps_plan="${STAGE_DIR}/.meta/${sps_slot}.plan"
    if ! {
        printf 'type=%s\n' "$sps_type"
        printf 'manager=%s\n' "$sps_manager"
        printf 'action=%s\n' "$sps_action"
        printf 'extra=%s\n' "$sps_extra"
        printf 'staged_path=%s\n' "$sps_staged"
        printf 'sha256=%s\n' "$sps_sha"
        printf 'bytes=%s\n' "$sps_bytes"
        printf 'pkg_name=%s\n' "$PKG_ARCHIVE_NAME"
        printf 'pkg_version=%s\n' "$PKG_ARCHIVE_VERSION"
        printf 'pkg_arch=%s\n' "$PKG_ARCHIVE_ARCH"
        printf 'dev=%s\n' "$sps_dev"
        printf 'inode=%s\n' "$sps_inode"
        printf 'boot_id=%s\n' "$sps_boot"
        printf 'owner_pid=%s\n' "$sps_caller_pid"
        printf 'owner_starttime=%s\n' "$sps_owner_start"
    } > "$sps_plan_tmp" || ! chmod 0600 "$sps_plan_tmp" || ! mv -T "$sps_plan_tmp" "$sps_plan"; then
        rm -f "$sps_plan_tmp" 2>/dev/null || true
        remove_slot_files "$sps_slot"
        echo "ERROR:stage-dir-invalid"
        return 1
    fi

    # Expose only the staged package bytes to the unprivileged invoking user's group
    # during verification and consent wait when elevated via sudo -n.
    if [ "$HELPER_UID" -eq 0 ] && [ -n "${SUDO_UID:-}" ] && [ "${SUDO_UID}" != "0" ]; then
        case "${SUDO_UID}:${SUDO_GID:-}" in
            *[!0-9:]*|*:)
                remove_slot_files "$sps_slot"
                echo "ERROR:stage-owner-invalid"
                return 1
                ;;
        esac
        if [ "${SUDO_GID:-0}" -le 0 ]; then
            remove_slot_files "$sps_slot"
            echo "ERROR:stage-owner-invalid"
            return 1
        fi
        if ! chown "0:${SUDO_GID}" "$sps_slot_dir" "$sps_staged" \
            || ! chmod 0710 "$sps_slot_dir" \
            || ! chmod 0640 "$sps_staged"; then
            remove_slot_files "$sps_slot"
            echo "ERROR:stage-owner-invalid"
            return 1
        fi
    fi

    STAGED_SLOT="$sps_slot"
    STAGED_PATH="$sps_staged"
    STAGED_ACTION="$sps_action"
    return 0
}

handle_fake_db_install() {
    hf_type="$1"
    hf_path="$2"
    hf_name="$3"
    hf_version="$4"
    hf_arch="$5"
    hf_extra="${6:-}"
    mkdir -p "${FAKE_PKG_DB}/${hf_type}"
    printf 'INSTALLED %s %s %s\n' "$hf_name" "$hf_version" "$hf_arch" > "${FAKE_PKG_DB}/${hf_type}/${hf_name}"
    if [ "$hf_name" = "solstone-journal" ] && [ -n "$FAKE_ROOT" ]; then
        if [ -z "$FAKE_JOURNAL_LAUNCHER" ] || [ ! -x "$FAKE_JOURNAL_LAUNCHER" ]; then
            echo "ERROR:install-failed"
            return 1
        fi
        fake_journal_dir="${FAKE_ROOT}/usr/bin"
        if [ -L "$FAKE_ROOT" ] || [ -L "$fake_journal_dir" ] || [ -L "${fake_journal_dir}/journal" ]; then
            echo "ERROR:install-failed"
            return 1
        fi
        mkdir -p "$fake_journal_dir"
        cp "$FAKE_JOURNAL_LAUNCHER" "${fake_journal_dir}/journal"
        chmod 0755 "${fake_journal_dir}/journal"
    fi
    if [ "$hf_extra" = "no-weak-deps" ]; then
        echo "$hf_path no-weak-deps" >> "${FAKE_PKG_DB}/install.log"
    else
        echo "$hf_path" >> "${FAKE_PKG_DB}/install.log"
    fi
    if ! installed_identity=$(handle_query_pkg "$hf_type" "$hf_name"); then
        echo "ERROR:install-failed"
        return 1
    fi
    if [ "$installed_identity" != "INSTALLED $hf_name $hf_version $hf_arch" ]; then
        echo "ERROR:install-failed"
        return 1
    fi
    echo "OK"
    return 0
}

handle_plan_pkg() {
    hpp_type="$1"
    hpp_path="$2"
    hpp_sha="$3"
    hpp_bytes="$4"
    hpp_caller_pid="$5"
    hpp_extra="${6:-}"
    stage_package_slot "$hpp_type" "$hpp_path" "$hpp_sha" "$hpp_bytes" "$hpp_caller_pid" "$hpp_extra" || return 1
    if ! plan_display=$(package_manager_command plan "$hpp_type" "$STAGED_ACTION" "$STAGED_PATH" "$hpp_extra"); then
        remove_slot_files "$STAGED_SLOT"
        return 1
    fi
    printf 'PLAN %s %s %s %s\n' "$hpp_type" "$STAGED_ACTION" "$STAGED_PATH" "$plan_display"
}

# The profiles use AppArmor 4 syntax. Keep older parsers outside this path.
# Prints nothing and returns 0 when this profile isn't ours to load here.
# Ubuntu blocks these windows with a setting, and with a rule for bwrap that
# systems made from it can have without the setting. That file stays when AppArmor
# is off, and nothing can be loaded then.
activate_app_profile() {
    profile=/usr/share/solstone-linux/apparmor/$1
    active=/etc/apparmor.d/$1
    [ -f "$profile" ] && [ -x /usr/sbin/apparmor_parser ] &&
        [ -f /etc/apparmor.d/abi/4.0 ] && /usr/bin/aa-enabled --quiet 2>/dev/null &&
        { [ "$(cat /proc/sys/kernel/apparmor_restrict_unprivileged_userns 2>/dev/null)" = 1 ] ||
            [ -e /etc/apparmor.d/bwrap-userns-restrict ]; } || return 0
    # Respect an administrator's existing profile. An existing link must name
    # the precise file installed by this package.
    if [ -L "$active" ]; then
        [ "$(readlink "$active")" = "$profile" ] || return 0
    elif [ -e "$active" ]; then
        return 0
    else
        ln -s "$profile" "$active" || return 1
    fi
    /usr/sbin/apparmor_parser -r "$active" >&2
}

activate_journal_profile() {
    [ "$1:$2" = deb:solstone-linux ] || return 0
    activate_app_profile solstone-linux-journal || { echo "ERROR:journal-profile-load-failed"; return 1; }
    # The tile window's profile never fails the install: without it, tiles
    # say they can't open on this computer and everything else works.
    activate_app_profile solstone-linux-tile ||
        echo "solstone-pkg-helper: the tile window profile did not load" >&2
    return 0
}

verify_and_apply_staged_slot() {
    vas_type="$1"
    vas_path="$2"
    vas_action="$3"
    vas_sha="$4"
    vas_bytes="$5"
    vas_extra="${6:-}"
    vas_log_path="${7:-$vas_path}"
    if ! is_valid_sha256 "$vas_sha" || ! is_valid_pkg_bytes "$vas_bytes"; then
        echo "ERROR:plan-invalid"
        return 1
    fi
    ensure_stage_dir || return 1
    if ! parse_staged_slot_path "$vas_path"; then
        echo "ERROR:stale-plan"
        return 1
    fi
    ACTIVE_APPLY_SLOT="$PARSED_SLOT"

    if ! read_plan_record "$PARSED_PLAN"; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    if ! vas_live_manager=$(resolve_manager_name "$vas_type"); then
        cleanup_apply_slot
        echo "ERROR:unsupported-pkg-type"
        return 1
    fi
    if [ "$PLAN_TYPE" != "$vas_type" ] || [ "$PLAN_MANAGER" != "$vas_live_manager" ] \
        || [ "$PLAN_ACTION" != "$vas_action" ] || [ "$PLAN_EXTRA" != "$vas_extra" ] \
        || [ "$PLAN_STAGED_PATH" != "$vas_path" ]; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    if [ "$PLAN_SHA256" != "$vas_sha" ] || [ "$PLAN_BYTES" != "$vas_bytes" ]; then
        cleanup_apply_slot
        echo "ERROR:digest-mismatch"
        return 1
    fi
    if [ -L "$PARSED_SLOT_DIR" ] || [ ! -d "$PARSED_SLOT_DIR" ] || [ -L "$vas_path" ] || [ ! -f "$vas_path" ]; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    if ! check_dir_owner_and_mode "$PARSED_SLOT_DIR" "$HELPER_UID" 0; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    if ! vas_stat=$(stat -c '%u %h %a %d %i %s' "$vas_path" 2>/dev/null); then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    # shellcheck disable=SC2086
    set -- $vas_stat
    if [ $# -ne 6 ] || [ "$1" != "$HELPER_UID" ] || [ "$2" -ne 1 ]; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    case "$3" in ''|*[!0-7]*) cleanup_apply_slot; echo "ERROR:stale-plan"; return 1 ;; esac
    vas_file_oct="0${3}"
    if [ $(( vas_file_oct & 0022 )) -ne 0 ] || [ "$4" != "$PLAN_DEV" ] || [ "$5" != "$PLAN_INODE" ]; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi
    if [ "$6" != "$vas_bytes" ]; then
        cleanup_apply_slot
        echo "ERROR:digest-mismatch"
        return 1
    fi

    if [ "$ALLOW_TEST_FLAGS" -ne 1 ] || [ "$HELPER_UID" -eq 0 ] || [ ! -d "$FAKE_PKG_DB" ]; then
        refresh_package_index "$vas_type"
    fi

    # Set package-manager-time permissions strictly right before final hash & exec.
    if [ "$HELPER_UID" -eq 0 ]; then
        case "$vas_type" in
            rpm)
                if ! chown 0:0 "$PARSED_SLOT_DIR" "$vas_path" \
                    || ! chmod 0700 "$PARSED_SLOT_DIR" \
                    || ! chmod 0600 "$vas_path"; then
                    cleanup_apply_slot
                    echo "ERROR:stage-dir-invalid"
                    return 1
                fi
                ;;
            deb)
                if ! chown 0:0 "$PARSED_SLOT_DIR" "$vas_path" \
                    || ! chmod 0711 "$PARSED_SLOT_DIR" \
                    || ! chmod 0644 "$vas_path"; then
                    cleanup_apply_slot
                    echo "ERROR:stage-dir-invalid"
                    return 1
                fi
                ;;
        esac
    fi

    if ! vas_actual_bytes=$(stat -c '%s' "$vas_path" 2>/dev/null) || [ "$vas_actual_bytes" != "$vas_bytes" ]; then
        cleanup_apply_slot
        echo "ERROR:digest-mismatch"
        return 1
    fi
    if ! vas_actual_sha=$(sha256sum -- "$vas_path" 2>/dev/null | awk 'NR == 1 { print $1 }') \
        || [ "$vas_actual_sha" != "$vas_sha" ]; then
        cleanup_apply_slot
        echo "ERROR:digest-mismatch"
        return 1
    fi
    if ! vas_identity=$(parse_archive_identity "$vas_type" "$vas_path" 2>/dev/null); then
        cleanup_apply_slot
        echo "ERROR:archive-unparseable ${PARSED_FNAME}"
        return 1
    fi
    # shellcheck disable=SC2086
    set -- $vas_identity
    if [ $# -ne 3 ] || [ "$1" != "$PLAN_PKG_NAME" ] || [ "$2" != "$PLAN_PKG_VERSION" ] || [ "$3" != "$PLAN_PKG_ARCH" ]; then
        cleanup_apply_slot
        echo "ERROR:archive-unparseable ${PARSED_FNAME}"
        return 1
    fi

    case "$vas_type" in
        deb)
            current_action="reinstall"
            ;;
        rpm)
            if ! resolve_rpm_action "$PLAN_PKG_NAME" "INSTALLED $PLAN_PKG_NAME $PLAN_PKG_VERSION $PLAN_PKG_ARCH"; then
                cleanup_apply_slot
                return 1
            fi
            current_action="$RESOLVED_ACTION"
            ;;
    esac
    if [ "$current_action" != "$vas_action" ]; then
        cleanup_apply_slot
        echo "ERROR:stale-plan"
        return 1
    fi

    if [ "$ALLOW_TEST_FLAGS" -eq 1 ] && [ "$HELPER_UID" -ne 0 ] && [ -n "$FAKE_PKG_DB" ] && [ -d "$FAKE_PKG_DB" ]; then
        vas_rc=0
        handle_fake_db_install "$vas_type" "$vas_log_path" "$PLAN_PKG_NAME" "$PLAN_PKG_VERSION" "$PLAN_PKG_ARCH" "$vas_extra" || vas_rc=$?
        cleanup_apply_slot
        return "$vas_rc"
    fi
    if ! package_manager_command exec "$vas_type" "$vas_action" "$vas_path" "$vas_extra"; then
        cleanup_apply_slot
        echo "ERROR:install-failed"
        return 1
    fi
    if ! installed_identity=$(handle_query_pkg "$vas_type" "$PLAN_PKG_NAME"); then
        cleanup_apply_slot
        echo "ERROR:install-failed"
        return 1
    fi
    if [ "$installed_identity" != "INSTALLED $PLAN_PKG_NAME $PLAN_PKG_VERSION $PLAN_PKG_ARCH" ]; then
        cleanup_apply_slot
        echo "ERROR:install-failed"
        return 1
    fi
    if ! activate_journal_profile "$vas_type" "$PLAN_PKG_NAME"; then
        cleanup_apply_slot
        return 1
    fi
    cleanup_apply_slot
    echo "OK"
}

handle_apply_pkg() {
    verify_and_apply_staged_slot "$1" "$2" "$3" "$4" "$5" "${6:-}" "$2"
}

handle_install_pkg() {
    hip_type="$1"
    hip_src="$2"
    hip_sha="$3"
    hip_bytes="$4"
    hip_extra="${5:-}"
    stage_package_slot "$hip_type" "$hip_src" "$hip_sha" "$hip_bytes" "$$" "$hip_extra" || return 1
    verify_and_apply_staged_slot "$hip_type" "$STAGED_PATH" "$STAGED_ACTION" "$hip_sha" "$hip_bytes" "$hip_extra" "$STAGED_PATH"
}

handle_remove_pkg() {
    pkg_type="$1"
    pkg_name="$2"
    validate_name "$pkg_name"

    if [ "$ALLOW_TEST_FLAGS" -eq 1 ] && [ "$HELPER_UID" -ne 0 ] && [ -n "$FAKE_PKG_DB" ] && [ -d "$FAKE_PKG_DB" ]; then
        if ! rm -f "${FAKE_PKG_DB}/${pkg_type}/${pkg_name}" \
            || ! printf '%s\n' "$pkg_name" >> "${FAKE_PKG_DB}/remove.log"; then
            echo "ERROR:remove-failed"
            return 1
        fi
        if [ "$pkg_name" = "solstone-journal" ] && [ -n "$FAKE_ROOT" ]; then
            if ! rm -f "${FAKE_ROOT}/usr/bin/journal"; then
                echo "ERROR:remove-failed"
                return 1
            fi
        fi
        echo "OK"
        return 0
    fi

    if [ "$pkg_type" = "deb" ]; then
        if ! dpkg -r "$pkg_name" >&2; then echo "ERROR:remove-failed"; return 1; fi
        # Each profile is removed on its own: one failing doesn't leave the other.
        unload_failed=0
        for name in solstone-linux-journal solstone-linux-tile; do
            profile=/usr/share/solstone-linux/apparmor/$name
            active=/etc/apparmor.d/$name
            [ "$pkg_name" = solstone-linux ] || continue
            [ "$(readlink "$active" 2>/dev/null)" = "$profile" ] || continue
            # Delete only the registration made for our own package.
            if [ -x /usr/sbin/apparmor_parser ] &&
                grep -qF "$name (" /sys/kernel/security/apparmor/profiles 2>/dev/null; then
                printf 'profile %s {}\n' "$name" | /usr/sbin/apparmor_parser -R >&2 || unload_failed=1
            fi
            # The link goes either way: its target left with the package.
            rm -- "$active" || unload_failed=1
        done
        [ "$unload_failed" = 0 ] || return 1
        echo "OK"
    elif [ "$pkg_type" = "rpm" ]; then
        if ! rpm -e "$pkg_name" >&2; then echo "ERROR:remove-failed"; return 1; fi
        echo "OK"
    else
        echo "ERROR:unsupported-pkg-type" >&2
        exit 1
    fi
}

handle_write_receipt() {
    len="$1"
    case "$len" in
        ''|*[!0-9]*)
            echo "ERROR:invalid-length" >&2
            exit 1
            ;;
    esac

    receipt_dir=$(dirname "$RECEIPT_FILE")
    if [ -L "$receipt_dir" ] || [ -L "$RECEIPT_FILE" ] || [ -d "$RECEIPT_FILE" ] || { [ -e "$RECEIPT_FILE" ] && [ ! -f "$RECEIPT_FILE" ]; }; then
        echo "ERROR:receipt-dest-invalid"
        return 1
    fi
    if ! mkdir -p "$receipt_dir"; then
        echo "ERROR:receipt-dest-invalid"
        return 1
    fi
    if ! chmod 0755 "$receipt_dir"; then
        echo "ERROR:receipt-dest-invalid"
        return 1
    fi

    tmp_file="${RECEIPT_FILE}.tmp.$$"
    if ! head -c "$len" > "$tmp_file"; then
        rm -f "$tmp_file"
        echo "ERROR:receipt-truncated"
        return 1
    fi
    actual_len=$(wc -c < "$tmp_file" | tr -d '[:space:]')
    if [ "$actual_len" != "$len" ]; then
        rm -f "$tmp_file"
        echo "ERROR:receipt-truncated"
        return 1
    fi
    if ! chmod 0644 "$tmp_file" || ! mv -T "$tmp_file" "$RECEIPT_FILE"; then
        rm -f "$tmp_file"
        echo "ERROR:receipt-dest-invalid"
        return 1
    fi
    echo "OK"
}

# Delete the receipt only when it records no component: zero bytes, or a
# header alone. A receipt that still records a component is refused.
handle_delete_receipt() {
    receipt_dir=$(dirname "$RECEIPT_FILE")
    if [ -L "$receipt_dir" ] || [ -L "$RECEIPT_FILE" ] || [ -d "$RECEIPT_FILE" ] || { [ -e "$RECEIPT_FILE" ] && [ ! -f "$RECEIPT_FILE" ]; }; then
        echo "ERROR:receipt-dest-invalid"
        return 1
    fi
    if [ -e "$RECEIPT_FILE" ]; then
        if grep -q '^\[component:' "$RECEIPT_FILE"; then
            echo "ERROR:receipt-not-empty"
            return 1
        elif [ "$?" -ne 1 ]; then
            echo "ERROR:receipt-read-failed"
            return 1
        fi
    fi
    if ! rm -f "$RECEIPT_FILE"; then
        echo "ERROR:receipt-dest-invalid"
        return 1
    fi
    echo "OK"
}

handle_read_receipt() {
    if [ ! -e "$RECEIPT_FILE" ] && [ ! -L "$RECEIPT_FILE" ]; then
        return 0
    fi
    if [ -L "$RECEIPT_FILE" ] || [ ! -f "$RECEIPT_FILE" ] || ! cat "$RECEIPT_FILE"; then
        echo "ERROR:receipt-read-failed"
        return 1
    fi
}

# Main command processing loop.
acquire_lock

while IFS= read -r line || [ -n "$line" ]; do
    [ -z "$line" ] && continue
    # Reject shell metacharacters in command line.
    case "$line" in
        *\;*|*\&*|*\|*|*\`*|*\$*|*\(*|*\)*|*\<*|*\>*|*\\*)
            echo "ERROR:metacharacters-rejected" >&2
            exit 1
            ;;
    esac

    # shellcheck disable=SC2086
    set -- $line
    opcode="${1:-}"

    case "$opcode" in
        PING)
            if [ $# -ne 1 ]; then
                echo "ERROR:invalid-ping-operands" >&2
                exit 1
            fi
            echo "PONG"
            ;;
        SWEEP_PKG_STAGE)
            if [ $# -ne 2 ]; then
                echo "ERROR:invalid-sweep-operands" >&2
                exit 1
            fi
            handle_sweep_pkg_stage "$2"
            ;;
        CLEAN_PKG_STAGE)
            if [ $# -ne 3 ]; then
                echo "ERROR:invalid-clean-operands" >&2
                exit 1
            fi
            handle_clean_pkg_stage "$2" "$3"
            ;;
        QUERY_PKG)
            if [ $# -ne 3 ]; then
                echo "ERROR:invalid-query-operands" >&2
                exit 1
            fi
            handle_query_pkg "$2" "$3"
            ;;
        INSTALL_PKG)
            if [ $# -eq 5 ]; then
                handle_install_pkg "$2" "$3" "$4" "$5"
            elif [ $# -eq 6 ] && [ "$6" = "no-weak-deps" ]; then
                handle_install_pkg "$2" "$3" "$4" "$5" "$6"
            else
                echo "ERROR:invalid-install-operands" >&2
                exit 1
            fi
            ;;
        PLAN_PKG)
            if [ $# -eq 6 ]; then
                handle_plan_pkg "$2" "$3" "$4" "$5" "$6"
            elif [ $# -eq 7 ] && [ "$7" = "no-weak-deps" ]; then
                handle_plan_pkg "$2" "$3" "$4" "$5" "$6" "$7"
            else
                echo "ERROR:invalid-plan-operands" >&2
                exit 1
            fi
            ;;
        APPLY_PKG)
            if [ $# -eq 6 ]; then
                extra_opt=""
            elif [ $# -eq 7 ] && [ "$7" = "no-weak-deps" ]; then
                extra_opt="$7"
            else
                echo "ERROR:invalid-apply-operands" >&2
                exit 1
            fi
            case "$2" in
                deb)
                    if [ "$4" != "reinstall" ]; then
                        echo "ERROR:invalid-apply-operands" >&2
                        exit 1
                    fi
                    ;;
                rpm)
                    case "$4" in
                        install|reinstall) ;;
                        *)
                            echo "ERROR:invalid-apply-operands" >&2
                            exit 1
                            ;;
                    esac
                    ;;
                *)
                    echo "ERROR:invalid-apply-operands" >&2
                    exit 1
                    ;;
            esac
            if [ -n "$extra_opt" ]; then
                handle_apply_pkg "$2" "$3" "$4" "$5" "$6" "$extra_opt"
            else
                handle_apply_pkg "$2" "$3" "$4" "$5" "$6"
            fi
            ;;
        REMOVE_PKG)
            if [ $# -ne 3 ]; then
                echo "ERROR:invalid-remove-operands" >&2
                exit 1
            fi
            handle_remove_pkg "$2" "$3"
            ;;
        WRITE_ETC_RECEIPT)
            if [ $# -ne 2 ]; then
                echo "ERROR:invalid-write-receipt-operands" >&2
                exit 1
            fi
            handle_write_receipt "$2"
            ;;
        DELETE_ETC_RECEIPT)
            if [ $# -ne 1 ]; then
                echo "ERROR:invalid-delete-receipt-operands" >&2
                exit 1
            fi
            handle_delete_receipt
            ;;
        READ_ETC_RECEIPT)
            if [ $# -ne 1 ]; then
                echo "ERROR:invalid-read-receipt-operands" >&2
                exit 1
            fi
            handle_read_receipt
            ;;
        *)
            echo "ERROR:unknown-opcode:$opcode" >&2
            exit 1
            ;;
    esac
done
