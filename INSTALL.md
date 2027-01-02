# install solstone

use this guide with the person whose device this is. save the installer before running it so a download failure cannot look like a successful installation:

```sh
curl -fsSL https://solstone.app/install.sh -o install.sh
sh install.sh --help
```

check that the download succeeded. `https://solstone.app/platform-install.sh` is a byte-identical compatibility URL.

## macos

on an Apple Silicon mac running macos 15 or newer, the installer can acquire the journal app, the solstone app, or both:

```sh
sh install.sh --components journal --dry-run --non-interactive --json
sh install.sh --components app --dry-run --non-interactive --json
sh install.sh --components all --non-interactive --json
```

the apps go in `/Applications`. downloaded apps are checked for the expected sol pbc signature, identity, and Gatekeeper acceptance before installation. the installer does not use `sudo`, fall back to `~/Applications`, or install a raw journal runtime, wrapper, or launchd service. Intel macs and older macos versions refuse before mutation.

after acquisition, open the journal app. it owns journal setup, verified legacy adoption, and journal updates. each native app keeps its own version and updates through its signed in-app channel. `--upgrade` is not a second update path on mac.

## linux

on linux, the installer installs the journal or the desktop app from signed releases. `cli` installs the journal tools without setting up a local journal. terminal is part of the solstone app, turned on in it, and needs tmux on the computer. an owner who has solstone for tmux moves it with `solstone update`, or with `curl -fsSL https://solstone.app/install.sh | sh -s -- --upgrade --components tmux` when only solstone for tmux is installed.

### check what is already there

read the existing receipts before choosing a new installation:

- tree installs: `${XDG_DATA_HOME:-$HOME/.local/share}/solstone/install.conf`
- package installs: `/etc/solstone/install.conf`
- repository installs: `/etc/apt/sources.list.d/solstone.sources`, `/etc/yum.repos.d/solstone.repo`, or `/etc/zypp/repos.d/solstone.repo`
- journal-only installs: `$HOME/.local/solstone-journal/install-receipt`

keep the existing prefix and route. use `--upgrade` for a platform-owned installation; it selects installed components and does not add new ones. an installation from the signed apt, dnf or zypper repository has no `install.conf` receipt: `solstone update --check` recognizes it from the installed packages and repository file, and you can update it with your package manager (`sudo apt update && sudo apt upgrade`, `sudo dnf upgrade` or `sudo zypper update`), or with `solstone update` on debian, ubuntu, fedora and RHEL. a journal or desktop app installed from a standalone `.deb` or `.rpm` without a repository file or this installer has no receipt: the installer checks every file the package installed against the signed release, records it as a package install if they all match, and refuses with nothing changed if one doesn't. an older package is replaced with the current signed one. any run except `--route tree` does this, `--upgrade` included. `--upgrade` updates a journal-only installation in `$HOME/.local/solstone-journal` to the current signed release where it is and records it as a tree install, and from then on it updates with this installer. from journal 2.0.75, `solstone update` does the same. if the installer can't confirm the journal, it refuses with nothing changed and the journal works as before. do not delete receipts or create a second journal to get past an ownership refusal.

### choose together

choose `journal` for a journal on this device, or `cli` for the tools alone. they are alternative roles for the same download. add `desktop` as needed. `all` selects the journal and available apps; `capture` selects the cli and available apps. the signed catalogue determines availability on this architecture.

the default is a tree under `$HOME/.local`, owned by the current account. `--route package` uses apt on debian/ubuntu or dnf on fedora, with sudo for package operations. run as the person who will use solstone so service setup belongs to their account. agents should use `--non-interactive --json`; use `--no-start` when service setup must wait for the person's session.

### install and verify

the help lists options and prerequisites. the installer uses minisign to verify releases and downloads a pinned copy if you don't have it. the journal's local models also need the OpenMP runtime (`libgomp1` on debian/ubuntu, `libgomp` on fedora). package installation resolves declared dependencies.

preview the agreed selection, then install it:

```sh
sh install.sh --components cli,desktop --dry-run --non-interactive --json
sh install.sh --components cli,desktop --non-interactive --json
```

a preview verifies release metadata and reads ownership. it does not install payloads, acquire installation locks, or change services. inspect refusals before proceeding. signature and digest verification are required.

stdout with `--json` is one JSON document; diagnostics go to stderr. check both the exit status and each component's status. `target_version` identifies the selected release, including on a failed attempt; it is null for removal. a later failure can leave earlier components successfully installed and recorded.

follow the printed PATH instructions. for a tree installation, the journal tools live at `PREFIX/current/bin/solstone`; app launchers live under `PREFIX/bin`. when app PATH configuration is enabled, source `${XDG_CONFIG_HOME:-$HOME/.config}/solstone/env` in the current shell and add that source command to the appropriate shell startup file if needed. `--no-path` leaves this to you.

verify the tools you selected with `solstone journal --version` or `solstone-linux --version`. for a local journal, run `solstone journal service status`. on systemd hosts, check `systemctl --user status solstone` or `solstone-linux` as applicable. installation completion means the selected setup commands succeeded; it is not a claim that intake, pairing, models, or every background service is healthy. screen and audio need the owner's desktop session; terminal does not.

### opening your journal on linux

the desktop app opens your journal in its own window. it includes WebKit and uses your computer's GTK, graphics drivers and GStreamer media plugins. keep recommended packages enabled for a graphical install. a portable install uses the libraries on your computer. if the window cannot open, your journal opens in your browser.

if glow, tiles or the journal window can't open, run `solstone-linux doctor`. it checks the journal window separately from glow and tiles. if a library is missing, it names the library and gives you an install command when it knows which package to use.

on some ubuntu and linux mint systems, the app can't start the sandbox that keeps web content separate from the rest of the app. keep your current installation. you can still use your journal in your browser. for help, visit [support.solstone.app](https://support.solstone.app). without `--json`, the installer also shows problems the app can identify.

new versions of the packaged app come from your system's updater, once you [add the solstone repository](https://solstone.app/install#linux-packages). with the packaged app on the same computer, a journal installed in your home folder stops installing new versions by itself. `solstone update` installs them.

### update or remove

```sh
sh install.sh --upgrade --dry-run --non-interactive --json
sh install.sh --upgrade --non-interactive --json
sh install.sh --components tmux --uninstall --dry-run --json
sh install.sh --components tmux --uninstall --non-interactive --json
```

from installer revision 37, a new copy of the solstone app installed on its own in your home folder checks once a day and installs available updates automatically. you can use a journal on another computer. to leave updates off, add `--no-auto-update` or `--no-start` when you install.

run `solstone-linux update --automatic status` to see whether automatic updates are on. use `on` or `off` in place of `status` to change it. if you installed just the app in your home folder with an earlier installer revision, run the installer once with `--components desktop --upgrade` before turning updates on.

if you installed with `--no-path`, use `~/.local/bin/solstone-linux` in place of `solstone-linux`. with a custom `--prefix`, use `bin/solstone-linux` under that folder. if the installer couldn't turn on updates or the app paused them after two failed attempts, run `solstone-linux update --automatic on` to resume daily checks. the app checks the signature before installing an update.

from journal 2.0.82, a new journal on the tree route updates itself once a day, and the installer says so when it finishes. with `--no-start` or `--no-auto-update` it stays off, and the journal's status pane asks once. `solstone update --automatic on`, `off` or `status` changes or shows it later. an automatic update never restarts the journal. with `desktop`, the solstone app updates too, and a running app restarts only when it changed. running the installer again leaves a solstone app that didn't change as it was, running or quit.

include the same `--prefix` for a custom tree. repeat `--no-start` and `--no-path` if those policies should continue. removal keeps journal data and does not remove unrelated packages or their dependencies.

add `--confirm-package-command` to show each linux package installation command and wait for approval before it runs. `--yes` approves only after that command is shown. without the flag, package installation stays unattended.

### install from the apt, dnf or zypper repository

on debian/ubuntu, fedora/RHEL and openSUSE, you can add the signed solstone repository instead of running `install.sh`. the repository provides three packages: `solstone` (installs both `solstone-journal` and `solstone-linux`), `solstone-journal` (your journal and CLI alone), and `solstone-linux` (the desktop app alone).

the repository is signed with the solstone OpenPGP key (`BD77BD200A710D13EDF1D2555BF7582BF7EBA751`), and the armored public key at `https://updates.solstone.app/linux/keys/solstone-archive-keyring.asc` has a companion `.minisig` signed by the platform release key (`RWR2OB7c67E4KfRo4OnyOoXnvfOl+sum7TG6LscqXmN8mv/Q55nlBzCD`).

on debian or ubuntu:

```sh
sudo install -m 0755 -d /etc/apt/keyrings
sudo wget -nv -O /etc/apt/keyrings/solstone-archive-keyring.gpg https://updates.solstone.app/linux/keys/solstone-archive-keyring.gpg
sudo chmod a+r /etc/apt/keyrings/solstone-archive-keyring.gpg
printf 'Types: deb\nURIs: https://updates.solstone.app/linux/apt\nSuites: release\nComponents: main\nArchitectures: %s\nSigned-By: /etc/apt/keyrings/solstone-archive-keyring.gpg\n' "$(dpkg --print-architecture)" | sudo tee /etc/apt/sources.list.d/solstone.sources >/dev/null
sudo apt update && sudo apt install solstone
```

on fedora or RHEL:

```sh
sudo rpmkeys --import https://updates.solstone.app/linux/keys/solstone-archive-keyring.asc
printf '[solstone]\nname=solstone\nbaseurl=https://updates.solstone.app/linux/rpm/release/$basearch\nenabled=1\ngpgcheck=1\nrepo_gpgcheck=1\ngpgkey=https://updates.solstone.app/linux/keys/solstone-archive-keyring.asc\n' | sudo tee /etc/yum.repos.d/solstone.repo >/dev/null
sudo dnf install solstone
```

on openSUSE:

```sh
sudo rpm --import https://updates.solstone.app/linux/keys/solstone-archive-keyring.asc
printf '[solstone]\nname=solstone\nenabled=1\nautorefresh=1\nbaseurl=https://updates.solstone.app/linux/rpm/release/$basearch\ntype=rpm-md\ngpgcheck=1\nrepo_gpgcheck=1\npkg_gpgcheck=1\ngpgkey=https://updates.solstone.app/linux/keys/solstone-archive-keyring.asc\n' | sudo tee /etc/zypp/repos.d/solstone.repo >/dev/null
sudo zypper refresh solstone && sudo zypper install --recommends solstone
```

packages install binaries under `/usr/bin` and do not start per-user services as root. after installing, set up the components you installed under your own account:

```sh
solstone journal setup
solstone-linux install-service
```

### when an operation stops

read stderr and the JSON result before retrying. package receipts retain pending installation or setup state so a matching retry can continue. a failed app tree update attempts to restore the previous active app. if recovery is incomplete, preserve the payload and receipts for inspection. successful earlier components stay installed.

journal setup is delegated to its versioned installer. before it runs, the platform receipt records the journal as pending, so if native setup fails, is interrupted, or finishes before the platform receipt can be saved, fix the problem the error reports, if any, then run the same command again: it continues the same install and records it. a journal in the install prefix that this installer has no record of (installed by hand, or left unrecorded when an installer before revision 6 stopped partway) is refused with a recovery command using the exact versioned bootstrap, its authenticated SHA-256 digest, and the original service/PATH flags. run that command from a writable scratch directory and require its digest check to pass. native recovery does not establish platform ownership; do not fabricate a platform receipt afterward. the public journal-only bootstrap is a separate entry point and may not accept the platform's role flags.

a killed process can leave files without a complete ownership record. preserve those files and receipts for inspection. an ownership refusal is a reason to investigate, not permission to remove a directory.
