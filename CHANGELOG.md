# changelog

## [Unreleased]

### changed

- the installer now speaks Vietnamese when your terminal is set to Vietnamese.
- the installer now speaks Marathi when your terminal is set to Marathi.
- on macos, the installer now marks both apps as `listed` when you run `--list --json`. it used to mark both as `failed` even when it listed them successfully.
- on linux, running the installer again could remove the solstone app if a library was missing. the installer now leaves the app in place so you can try again after installing the library.
- on linux, if you install just the solstone app in your home folder, it now checks for updates daily and installs them automatically. to leave updates off, add `--no-auto-update` when you install.
- on linux, an update that stopped before it reached the app's service could still restart the app. now it leaves the app running.
- on linux, the installer now shows what kept glow, tiles or the journal window from opening when the app can tell.
- on a new debian or ubuntu computer, a package install could leave out things that glow, tiles and the journal window need. now the installer refreshes apt's package list first.
- on linux, `solstone update` could refuse to run after you installed the solstone app as a system package next to an older journal in your home folder. now it updates both. if yours still refuses, run the installer again with `--upgrade`.
- the installer now speaks Japanese and Korean when your terminal is set to Japanese or Korean.
- the installer now speaks Indonesian when your terminal is set to Indonesian.
- on linux, when you move solstone for tmux to the solstone app over SSH on a computer with no desktop, the installer no longer installs desktop packages the app doesn't need there, or mentions an app menu.
- the installer is about a third smaller, and in languages other than English its messages appear sooner.
- the installer now speaks Brazilian Portuguese when your terminal is set to Portuguese. on linux, some messages while your journal installs are still in English.
- in installer revision 27, failed curl downloads no longer print raw `HTTP 000` (or code `000`). they say the download failed and suggest checking any error above and trying again.
- on macos, `--json` output now marks `verification_layers` as `not-completed` on `--list` and refusals. when `HOME` is unset, the installer now says a home directory is required to run the installer. it also refuses linux-only `--no-auto-update`, `--confirm-package-command`, and `--no-start-components` flags.
- on linux, post-quantum update verifier checks now say the installed verifier could not be confirmed instead of saying it became unavailable.
- on linux, package install and remove failures now tell you to check any output above.
- on linux, `--help` for `--no-auto-update` now says new default-route journal installs do not turn on daily automatic updates. this also covers installs that include the solstone app.
- on linux, the completion summary now shows each component's actual route on mixed installs and lists `--no-start-components` when service setup was skipped. it also states the outcome when the solstone for tmux move is not approved, fails, needs a later retry, or leaves the old install behind after moving.
- in installer revision 24, when updating a linux install that already uses post-quantum update verification (ML-DSA-65) or when started by your installed `solstone` command with verification inputs, this installer checks every downloaded release file against an ML-DSA-65-signed release offer alongside minisign. in that mode, it uses your installed `solstone` command to check minisign signatures when `minisign` is not on `PATH`. direct `curl | sh` runs the downloaded script before self-detection, so only updates started by your installed `solstone` command verify the installer itself first.
- on linux, managed updates now move forward only across the default and package routes. installing an older release, catalogue revision, journal, or version of the solstone app is refused with nothing changed, while upgrading past a retired solstone for tmux install still succeeds.
- on linux, a new journal installed on this installer's default route now updates itself once a day, and the installer says so when it finishes. `--no-auto-update` leaves it off. this needs journal 2.0.82 or later; the installer leaves an older journal as it was.
- on linux, running the installer again no longer restarts the solstone app when the app didn't change. a running app keeps running, and an app you quit stays quit.
- on linux, after the solstone app updates, the installer keeps the new version and the two before it, and removes older ones.
- on linux, a package install now ends by saying where to add the solstone repository, when it isn't set up yet, so updates come through your system's updater.
- in installer revision 22, a catalogue can name the installer published beside it, with its digest, so a journal can check that copy before it updates itself.
- on linux, removing the journal or the command-line tools with `--uninstall` now also takes out the PATH lines the journal's installer added to `~/.profile`, `~/.bashrc` and `~/.zshrc`. everything else in those files stays as it was.
- on linux, the installer now takes over a journal installed by the journal's own installer and updates it where it is from then on. it says so in one line. the journal stays where it is, and its service and PATH lines are kept. if the takeover can't finish, the journal keeps working with its own installer, where it is.
- on linux, a journal or the solstone app you installed from a `.deb` or `.rpm` by hand is now recorded as a package install once every file it installed matches the signed release, and `solstone update` updates it after that. if a file doesn't match, the installer stops and changes nothing.
- on linux, a computer with the 1.0 journal now installs with this installer on either route. setup replaces the old journal's commands and service, and keeps your journal.
- when the solstone app can't start because libraries it needs aren't installed, the installer now names them and how to install them, and once they're installed, running the installer again works.
- in installer revision 20, a new catalogue does not carry solstone for tmux, terminal is part of the solstone app, and upgrade asks before moving an installed solstone for tmux into it.
- on linux, installing the desktop app with this installer now sets it up to open `solstone:` links, so `open in the solstone app` on a pairing link's page opens the window with the link filled in. if you installed it before this, run the installer again with `--components desktop --upgrade`. if the button still goes nowhere, paste the pairing link in the solstone app's journal tab.
- on linux, when it finishes, the installer now says the solstone app's journal tab finds a journal on this computer and connects with one press.
- on linux, the installer now finishes setup with `solstone journal open /init`, which opens your journal with a one-time link, and it prints one setup step instead of two. without a desktop, it says to forward the ports over SSH, then run that command with `--print-url` and open the link on your other computer. an older journal still opens at its address.
- on an arm64 linux computer, the installer can now add the desktop app when the release includes it.
- when the installer asks what to install, it lists the current component names.

- on a linux computer with a desktop, the installer opens setup in your browser and shows where to add the solstone app. without a desktop, it prints how to finish setup and an SSH tunnel command for another computer.
- without a desktop, the SSH command the installer prints now forwards the agent port too, so an agent on the journal's computer can finish connecting from your other computer's browser.
- when the installer stops to ask what to install, its example is now the full `curl` command to run.
- installing the desktop app now adds solstone to your app menu, and removing it takes it out again.
- when it finishes, the installer now says to open solstone from your app menu and paste your pairing link in its journal tab. if the desktop app isn't installed yet, it shows the command that adds it.
- choosing everything on a computer without tmux no longer stops the install. the installer leaves out solstone for tmux and says how to add it later.
- in Spanish, French, German and Italian, the installer's messages are corrected and read more naturally.
