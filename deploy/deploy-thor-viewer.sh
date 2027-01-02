#!/usr/bin/env bash
# Run from Git Bash or Linux. SSH runs this same file with --apply on Thor.
set -euo pipefail

show_usage() {
    cat <<'EOF'
Usage: bash deploy/deploy-thor-viewer.sh [options]

With no options, open a tunnel to the running viewer on http://127.0.0.1:8765/.
  --deploy             Deploy the latest origin/main commit
  --snapshot           Deploy the local runtime files, including uncommitted edits
  --migrate-service    Deploy and switch from thor-world-dashboard to world-model-viewer
  --dry-run            Show the tunnel or deployment plan without connecting to Thor
  --open               Keep the deployment connection as a browser tunnel (default)
  --no-open            Exit after deployment instead of keeping a tunnel open
  --local-port 8765    Local browser port
  --host user@host     SSH destination (default: sam@100.107.49.117)
  --root /path         Project directory on Thor (default: discover it)
  --service name.service
                      Override automatic viewer service selection
  --system             Use an existing system service instead of a user service
  --port 8765          Viewer port on Thor
  --python /path       Python executable on Thor (default: project's .venv/bin/python)
EOF
}

website_files=(
    world_model/__main__.py
    world_model/user_interface/static/index.html
    world_model/user_interface/static/styles.css
    world_model/user_interface/static/controls.js
    world_model/user_interface/static/scene_renderer.js
)

package_snapshot() {
    local destination="$1" path
    git ls-files -z --cached --others --exclude-standard -- world_model > "$work/files"
    local files=()
    while IFS= read -r -d '' path; do
        if [[ -L "$path" ]]; then echo "Cannot deploy a symlink: $path" >&2; return 2; fi
        if [[ -f "$path" ]]; then files+=("$path"); fi
    done < "$work/files"

    for path in "${website_files[@]}"; do
        if [[ ! -f "$path" ]]; then
            echo "The snapshot is missing $path." >&2
            return 1
        fi
    done
    if $dry_run; then
        printf '%s\n' "${files[@]}"
    else
        printf '%s\0' "${files[@]}" | tar -cf "$destination" --null -T -
    fi
}

package_origin_main() {
    local destination="$1" revision path
    # Update the remote-tracking ref without checking out or merging anything.
    git fetch origin '+refs/heads/main:refs/remotes/origin/main'
    revision=$(git rev-parse --verify 'refs/remotes/origin/main^{commit}')
    echo "Source: origin/main at $revision"
    # An older main revision may still bundle the entire website in one HTML file.
    local required=("${website_files[@]}")
    if git cat-file -e "$revision:world_model/viewer/web_viewer.html" 2>/dev/null; then
        required=(world_model/__main__.py world_model/viewer/web_viewer.html)
    fi
    for path in "${required[@]}"; do
        if ! git cat-file -e "$revision:$path" 2>/dev/null; then
            echo "origin/main is missing $path. Use --snapshot to test your local checkout." >&2
            return 1
        fi
    done
    if $dry_run; then
        git ls-tree -r --name-only "$revision" -- world_model
    else
        git archive --format=tar --output="$destination" "$revision" world_model
    fi
}

upload_and_activate() {
    local archive="$1" remote_archive digest command
    # Include the launcher from this checkout so older commits can still be deployed.
    tar -rf "$archive" deploy/deploy-thor-viewer.sh
    digest=$(sha256sum "$archive")
    digest=${digest%% *}
    remote_archive=".thor-viewer-$(date +%s)-$$-$RANDOM.tar"
    local ssh_options=(-T -o ConnectTimeout=10)
    # Configuration values are validated locally before interpolating them.
    printf -v command 'umask 077; cat > "%s" && script=$(tar -xOf "%s" deploy/deploy-thor-viewer.sh) && test -n "$script" && printf "%%s\\n" "$script" | bash -s -- --apply "%s" "%s" "%s" "%s" "%s" "%s" "%s" "%s"' \
        "$remote_archive" "$remote_archive" "$remote_archive" "$root" "$unit" "$scope" "$port" "$digest" "$python" "$migrate"
    if $keep_tunnel; then
        ssh_options+=(-o ExitOnForwardFailure=yes -o ServerAliveInterval=30 -L "127.0.0.1:$local_port:127.0.0.1:$port")
        # A periodic write lets the remote wait end when the client disconnects.
        command+=' && echo "Viewer URL: http://127.0.0.1:'"$local_port"'/ (keep this terminal open)" && while sleep 15; do printf "\r" || exit; done'
    fi
    ssh "${ssh_options[@]}" "$host" "$command" < "$archive"
}

open_viewer_tunnel() {
    echo "After SSH sign-in, open http://127.0.0.1:$local_port/. Keep this terminal open."
    if $dry_run; then return; fi
    ssh -N -o ConnectTimeout=10 -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
        -L "127.0.0.1:$local_port:127.0.0.1:$port" "$host"
}

run_viewer_command() {
    local host=sam@100.107.49.117 root=auto unit=auto
    local scope=user port=8765 python=auto dry_run=false snapshot=false migrate=false
    local deploy=false keep_tunnel=true local_port=8765
    while (( $# )); do
        case "$1" in
            --host) host="$2"; shift ;;
            --root) root="$2"; shift ;;
            --service) unit="$2"; shift ;;
            --system) scope=system ;;
            --port) port="$2"; shift ;;
            --local-port) local_port="$2"; shift ;;
            --open) keep_tunnel=true ;;
            --no-open) keep_tunnel=false ;;
            --python) python="$2"; shift ;;
            --dry-run) dry_run=true ;;
            --deploy) deploy=true ;;
            --snapshot) snapshot=true; deploy=true ;;
            --migrate-service) migrate=true; deploy=true ;;
            --help|-h) show_usage; return ;;
            *) echo "Unknown option: $1" >&2; return 2 ;;
        esac
        shift
    done

    [[ "$host" =~ ^[A-Za-z0-9_.-]+@[A-Za-z0-9][A-Za-z0-9_.-]*$ &&
       ( "$unit" == auto || "$unit" =~ ^[A-Za-z0-9][A-Za-z0-9_.@-]*\.service$ ) &&
       "$port" =~ ^[1-9][0-9]{0,4}$ &&
       "$local_port" =~ ^[1-9][0-9]{0,4}$ ]] && (( port <= 65535 && local_port <= 65535 )) ||
        { echo 'Invalid SSH destination, service name, or port.' >&2; return 2; }
    if $migrate && [[ "$unit" != auto || "$scope" != user ]]; then
        echo '--migrate-service manages the two known user services. Omit --service and --system.' >&2
        return 2
    fi
    local path
    for path in "$root" "$python"; do
        [[ "$path" == auto || ( "$path" =~ ^/[-A-Za-z0-9_./]+$ && "$path" != / && "/$path/" != */../* ) ]] ||
            { echo "Expected an absolute Linux path: $path" >&2; return 2; }
    done

    if ! $deploy; then
        if ! $keep_tunnel; then
            echo '--no-open requires --deploy, --snapshot, or --migrate-service.' >&2
            return 2
        fi
        open_viewer_tunnel
        return
    fi

    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    work=$(mktemp -d)
    trap 'rm -f -- "$work/files" "$work/viewer.tar"; rmdir -- "$work"' EXIT
    local archive="$work/viewer.tar"
    echo "Target: $host ($root), $unit on port $port."
    if $snapshot; then
        local revision
        revision=$(git rev-parse HEAD)
        echo "Source: local snapshot based on $revision"
        package_snapshot "$archive"
    else
        package_origin_main "$archive"
    fi
    if ! $dry_run; then upload_and_activate "$archive"; fi
}

# Everything below this point is the activation path on Thor.

find_thor_checkout() {
    local package candidate
    local candidates=()
    while IFS= read -r -d '' package; do
        candidate=${package%/world_model/__main__.py}
        if [[ -f "$candidate/requirements.txt" ]]; then candidates+=("$candidate"); fi
    done < <(find "$HOME" -maxdepth 7 \( -name .git -o -name .cache -o -name .venv -o -name data -o -name recorder \) -prune \
        -o -type f -path '*/world_model/__main__.py' -print0)
    if [[ "${#candidates[@]}" != 1 ]]; then
        echo "Expected one Thor checkout under $HOME. Use --root to select the deployment directory." >&2
        if (( ${#candidates[@]} )); then printf '  %s\n' "${candidates[@]}" >&2; fi
        return 1
    fi
    printf '%s\n' "${candidates[0]}"
}

report_port_listener() {
    local listener pid directory
    listener=$(ss -H -ltnp "sport = :$port")
    printf '%s\n' "$listener" >&2
    while IFS= read -r pid; do
        directory=$(readlink "/proc/$pid/cwd" 2>/dev/null || true)
        if [[ -n "$directory" ]]; then printf 'PID %s working directory: %s\n' "$pid" "$directory" >&2; fi
        if [[ -r "/proc/$pid/cgroup" ]]; then cat "/proc/$pid/cgroup" >&2; fi
    done < <(printf '%s\n' "$listener" | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
}

# --deploy can package an older origin/main that still requires viewer flags.
viewer_launch_settings() {
    if [[ -f "$stage/world_model/config.py" ]]; then
        printf 'Environment=WORLD_MODEL_PORT=%s\nEnvironment=WORLD_MODEL_RECORDINGS_ROOT=%s\n' "$port" "$recordings_root"
        printf 'ExecStart=%s -m world_model\n' "$python"
    else
        printf 'ExecStart=%s -m world_model --replay --web --model none --web-port %s --recordings-root %s\n' \
            "$python" "$port" "$recordings_root"
    fi
}

install_viewer_service() {
    if [[ "$scope" != user ]]; then
        echo "System service $unit was not found." >&2
        return 1
    fi
    if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
        echo "Port $port is already in use. Check the listener before installing a viewer service." >&2
        report_port_listener
        return 1
    fi
    local config="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
    mkdir -p "$config"
    cat > "$config/$unit" <<EOF
[Unit]
Description=World Model Viewer

[Service]
WorkingDirectory=$root
$(viewer_launch_settings)
Restart=on-failure
RestartSec=2

[Install]
WantedBy=default.target
EOF
    "${systemctl_cmd[@]}" daemon-reload
    if [[ "$(loginctl show-user "$(id -un)" --property=Linger --value 2>/dev/null || true)" != yes ]]; then
        echo 'User lingering is disabled. The viewer may stop after the last SSH session closes.' >&2
    fi
}

wait_for_viewer() {
    local attempt
    for attempt in {1..15}; do
        if "${systemctl_cmd[@]}" is-active --quiet "$unit" &&
            curl --fail --silent --max-time 2 "http://127.0.0.1:$port/api/viewer" >/dev/null; then
            return 0
        fi
        sleep 1
    done
    return 1
}

report_viewer_failure() {
    echo "Service status and logs from the failed restart of $unit:" >&2
    "${systemctl_cmd[@]}" status "$unit" --no-pager --lines=0 >&2 || true
    if [[ "$scope" == user ]]; then
        journalctl --user -u "$unit" --since "$restart_started" --no-pager -n 35 >&2 || true
    else
        journalctl -u "$unit" --since "$restart_started" --no-pager -n 35 >&2 || true
    fi
}

finish_activation() {
    local status=$?
    rm -f -- "$archive"
    if $restore; then
        if [[ -n "$restart_started" ]]; then report_viewer_failure; fi
        echo "The new viewer did not become healthy. Restoring the previous package." >&2
        "${systemctl_cmd[@]}" stop "$unit" || true
        if [[ -d "$stage/previous" ]]; then
            if [[ -e "$root/world_model" ]]; then mv "$root/world_model" "$stage/failed" || return 1; fi
            mv "$stage/previous" "$root/world_model" || return 1
        fi
        if [[ -n "$launcher_override" ]]; then
            rm -f -- "$launcher_override"
            "${systemctl_cmd[@]}" daemon-reload || true
        fi
        if [[ -n "$migration_unit_file" ]]; then
            "${systemctl_cmd[@]}" disable "$unit" || true
            rm -f -- "$migration_unit_file"
            "${systemctl_cmd[@]}" daemon-reload || true
            if $old_enabled; then "${systemctl_cmd[@]}" enable "$previous_unit" || true; fi
        fi
        if $was_active; then "${systemctl_cmd[@]}" start "$previous_unit" || return 1; fi
    fi
    return "$status"
}

activate_viewer() (
    local archive="$PWD/$1" root="$2" unit="$3" scope="$4" port="$5" digest="$6" python="$7" migrate="$8"
    [[ "$1" =~ ^\.thor-viewer-[0-9]+-[0-9]+-[0-9]+\.tar$ ]] || exit 1
    local systemctl_cmd=(systemctl --user)
    if [[ "$scope" == system ]]; then systemctl_cmd=(sudo -n systemctl); fi
    local restore=false was_active=false stage restart_started=""
    local old_unit=thor-world-dashboard.service new_unit=world-model-viewer.service
    local migration_unit_file="" launcher_override="" old_enabled=false
    trap finish_activation EXIT
    trap 'exit 1' HUP INT TERM

    if [[ "$unit" == auto ]]; then
        unit="$new_unit"
        if ! $migrate && ! "${systemctl_cmd[@]}" cat "$new_unit" >/dev/null 2>&1 &&
            "${systemctl_cmd[@]}" cat "$old_unit" >/dev/null 2>&1; then
            unit="$old_unit"
        fi
    fi
    local previous_unit="$unit"
    if $migrate; then
        previous_unit="$old_unit"
        if "${systemctl_cmd[@]}" cat "$new_unit" >/dev/null 2>&1 ||
            ! "${systemctl_cmd[@]}" cat "$old_unit" >/dev/null 2>&1; then
            echo "Migration requires $old_unit to exist and $new_unit to be absent." >&2
            exit 1
        fi
    fi
    # The unit being replaced identifies the checkout to update.
    local service_exists=false working_directory="" launch_command=""
    if "${systemctl_cmd[@]}" cat "$previous_unit" >/dev/null 2>&1; then
        service_exists=true
        working_directory=$("${systemctl_cmd[@]}" show --property=WorkingDirectory --value "$previous_unit")
        launch_command=$("${systemctl_cmd[@]}" show --property=ExecStart --value "$previous_unit")
        if [[ "$root" == auto && -n "$working_directory" ]]; then root="$working_directory"; fi
    fi
    if [[ "$root" == auto ]]; then root=$(find_thor_checkout); fi
    [[ "$root" =~ ^/[-A-Za-z0-9_./]+$ ]] ||
        { echo "Unsupported project directory: $root" >&2; exit 1; }
    if $service_exists && [[ -z "$working_directory" || "$(realpath -- "$working_directory")" != "$(realpath -- "$root")" ]]; then
        echo "$unit is configured for '$working_directory', outside the selected project directory." >&2
        exit 1
    fi
    if ! $migrate && [[ "$launch_command" == *" --dashboard "* ]]; then
        echo "$previous_unit still uses the legacy dashboard command. Deploy with --migrate-service to replace the launcher." >&2
        exit 1
    fi
    if [[ "$python" == auto ]]; then
        python="$root/.venv/bin/python"
        if $migrate && [[ "$launch_command" =~ ^\{[[:space:]]path=(/[-A-Za-z0-9_.]+(/[-A-Za-z0-9_.]+)*/python[0-9.]*)[[:space:]] ]]; then
            python="${BASH_REMATCH[1]}"
        elif $service_exists && ! $migrate && [[ ! -x "$python" ]]; then
            # The running unit keeps its own ExecStart. This interpreter only checks syntax.
            python=$(command -v python3)
        fi
    fi
    echo "Thor project: $root"
    test -d "$root/world_model" || { echo "Project package is missing at $root/world_model" >&2; exit 1; }
    test -x "$python" || { echo "Project Python is missing at $python. Use --python to select its path." >&2; exit 1; }
    local dependency
    for dependency in curl ss flock; do command -v "$dependency" >/dev/null; done
    printf '%s  %s\n' "$digest" "$archive" | sha256sum --check --status

    exec 9>"$root/.viewer-deploy.lock"
    flock -n 9 || { echo "Another viewer deployment is in progress" >&2; exit 1; }
    stage=$(mktemp -d "$root/.viewer-deploy.XXXXXXXX")
    tar -xf "$archive" -C "$stage" --wildcards 'world_model/*'
    test -f "$stage/world_model/__main__.py"
    "$python" -m compileall -q "$stage/world_model"

    local recordings_root="$root/recorder" upgrade_launcher=false
    if [[ "$launch_command" =~ [[:space:]]--recordings-root[[:space:]](/[-A-Za-z0-9_./]+) ]]; then
        recordings_root="${BASH_REMATCH[1]}"
    fi
    if ! $migrate && [[ -f "$stage/world_model/config.py" && "$launch_command" == *" -m world_model --"* ]]; then
        if [[ "$scope" != user || ! "$launch_command" =~ ^\{[[:space:]]path=(/[-A-Za-z0-9_./]+/python[0-9.]*)[[:space:]] ]]; then
            echo "Update $unit to run python -m world_model with WORLD_MODEL_PORT and WORLD_MODEL_RECORDINGS_ROOT." >&2
            exit 1
        fi
        python="${BASH_REMATCH[1]}"
        upgrade_launcher=true
    fi
    if ! $service_exists; then install_viewer_service; fi

    # From here on, a failed command triggers rollback in finish_activation.
    if "${systemctl_cmd[@]}" is-active --quiet "$previous_unit"; then was_active=true; fi
    restore=true
    if $migrate; then
        local config="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user"
        mkdir -p "$config"
        "${systemctl_cmd[@]}" cat "$previous_unit" > "$stage/migrated.service"
        # Keep the old service configuration, with a launch command for this viewer.
        printf '\n[Service]\nExecStart=\n' >> "$stage/migrated.service"
        viewer_launch_settings >> "$stage/migrated.service"
        (set -o noclobber; cat "$stage/migrated.service" > "$config/$unit")
        migration_unit_file="$config/$unit"
        if "${systemctl_cmd[@]}" is-enabled --quiet "$previous_unit"; then old_enabled=true; fi
        "${systemctl_cmd[@]}" daemon-reload
        echo "Migrating $previous_unit to $unit."
    elif $upgrade_launcher; then
        # Keep the original unit intact so rollback can remove just this override.
        local overrides="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$unit.d"
        mkdir -p "$overrides"
        { printf '[Service]\nExecStart=\n'; viewer_launch_settings; } > "$stage/viewer.conf"
        (set -o noclobber; cat "$stage/viewer.conf" > "$overrides/90-world-model.conf")
        launcher_override="$overrides/90-world-model.conf"
        "${systemctl_cmd[@]}" daemon-reload
        echo "Updated viewer launch settings in $launcher_override"
    fi
    "${systemctl_cmd[@]}" stop "$previous_unit"
    if [[ -n "$(ss -H -ltn "sport = :$port")" ]]; then
        echo "Port $port is still in use after stopping $unit." >&2
        report_port_listener
        exit 1
    fi
    mv "$root/world_model" "$stage/previous"
    mv "$stage/world_model" "$root/world_model"
    restart_started=$(date '+%Y-%m-%d %H:%M:%S')
    "${systemctl_cmd[@]}" restart "$unit"
    wait_for_viewer
    if $migrate; then
        if $old_enabled; then "${systemctl_cmd[@]}" enable "$unit"; fi
        "${systemctl_cmd[@]}" disable "$previous_unit"
        echo "Retained $previous_unit for rollback."
    fi
    restore=false
    echo "Viewer is healthy on port $port. Previous package: $stage/previous"
    exit 0
)

if [[ "${1:-}" == --apply ]]; then
    shift
    activate_viewer "$@"
else
    run_viewer_command "$@"
fi
