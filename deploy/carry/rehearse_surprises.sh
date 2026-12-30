# shellcheck shell=bash disable=SC2154  # part of rehearse_native.sh, which sets the names
# The surprises c09 can hold for this kit, one scenario each, on a server put back to its first state. The numbers
# are those of the list of 2026-12-31 (surprises.md). A scenario states what the operator needs; it does not say how the
# kit must do it. A FAIL here does not end the round.
#
# Gaps that the kit still has, by the number in that list. A scenario of one of them that does not hold is printed as
# KNOWN-GAP, not FAIL. The pull request that closes a gap takes its number out of this line; from then on it is a FAIL.
known_gaps=""

fresh_server() {  # the base's code started by hand, a kit that never ran, nothing at boot
  root bash -c '
    systemctl disable --now traffic-ai-api; rm -f /etc/systemd/system/traffic-ai-api.service; systemctl daemon-reload
    pkill -9 -f "^ssh -tt"; pkill -9 -f "$2/site.sh"; pkill -9 -f "[p]ython3 main.py"; crontab -r -u "$3"
    umount "${2%/kit}"; rm -rf "${2%/kit}" "$1/.site_new" "/home/$3/.traffic-ai-boot" "$1/.venv/lib/python3.12/site-packages/rehearsal_slow.pth"
    cd "$1" && rm -rf main.py utils runtime.env DEPLOYED_VERSION scripts/gpu_residency_probe.py; find tracking -name "*.py" -delete' _ "$app" "$kit" "$user" >/dev/null 2>&1
  # The brackets above keep pkill from this very shell, whose command line holds the same words.
  [ -z "$(root sh -c "ls -d $kit $app/DEPLOYED_VERSION $app/utils /etc/systemd/system/traffic-ai-api.service 2>/dev/null")" ] || fail "setup: the last scenario was not cleaned up"
  root tar -xf - -C "$app" --exclude='weights/*' < "$work/base.tar" && root chown -R "$user:$user" "$app/main.py" "$app/utils" "$app/tracking" || fail "setup: the base's code"
  root scp -q -r "/srv/in/$name" "$user@127.0.0.1:" || fail "setup: the kit was not copied"
  start_by_hand; wait_health 300 || fail "setup: $base did not start"
}
stop_api() { root pkill -9 -f 'python3 main.py'; sleep 1; ! health >/dev/null || fail "setup: the API still answers"; }
api_stops() { local i=0; while health >/dev/null; do i=$((i+1)); [ $i -lt 600 ] || fail "setup: the apply never stopped the API"; done; }
power_cycle() { docker kill "$ctr" >/dev/null && docker start "$ctr" >/dev/null || fail "setup: restart"; until login true 2>/dev/null; do sleep 1; done; }
new_code_answers() { health | grep -q '"worker_pid"'; }  # only the new version reports it
# The operator reads what the kit printed last and types the first command it names that is not check, status or probe.
follow_the_kit() {
  local cmd
  cmd="$(grep -oE "([A-Z_]+=[^ <>]+ )*bash [^ ]*run\.sh (start|apply|rollback)" "$work/out.txt" | head -1)"
  [ -n "$cmd" ] || fail "the API is down and the kit names no command that starts it: $(grep -E '>>>|Why:' "$work/out.txt" | tr -s ' \n' ' ')"
  echo "  the kit says: $cmd"
  login "$cmd" > "$work/out.txt" 2>&1 || { tail -15 "$work/out.txt" | indent "$step"; fail "the command it named ended with an error"; }
  wait_health 120 || fail "the command it named did not start the API"
}

down_on_arrival() { stop_api; kit_run check; follow_the_kit; }
reboot_after_done() {
  apply_ok; power_cycle
  if wait_health 120; then new_code_answers || fail "the old code answers"; return; fi
  kit_run check; follow_the_kit
  new_code_answers || fail "the update was DONE, and now the old code answers"
}
reboot_in_apply() {
  start_apply; apply_reaches "installing and restarting the API"; api_stops
  power_cycle
  wait_health 60 || { kit_run check; follow_the_kit; }
  [ "$(version)" = "$head" ] || kit_run apply || fail "one apply after the reboot must finish the update"
  new_code_answers || fail "the old code answers"
}
killed_apply() {
  start_apply; apply_reaches "installing and restarting the API"; api_stops
  kill_apply; echo "  the apply is killed (kill -9) while the API is stopped"
  kit_run apply && said ">>> DONE" || fail "one apply after the cut must finish the update"
}
terminal_killed_in_plan() {
  start_apply "CHOICE=1 bash $kit/run.sh"; apply_reaches "backup of running code"; drop_ssh; apply_ends; on_new; wait_health 60
  kit_run status
  [ "$(root systemctl is-enabled traffic-ai-api 2>/dev/null)" != enabled ] || return 0
  local cmd; cmd="$(grep "START AT BOOT IS NOT SET UP YET" "$work/out.txt" | grep -oE "BOOT_HOW=[a-z]+ bash [^ ]*run\.sh boot" | head -1)"
  [ -n "$cmd" ] || fail "the operator chose the systemd service, the update is DONE, no service exists and nothing names the command for it"
  echo "  the kit says: $cmd"
  login "$cmd" > "$work/out.txt" 2>&1 || { tail -15 "$work/out.txt" | indent "$step"; fail "the command it named ended with an error"; }
  [ "$(root systemctl is-active traffic-ai-api)$(root systemctl is-enabled traffic-ai-api)" = activeenabled ] || fail "the command it named set up no service"
  on_new
}
rollback_while_the_service_crashes() {
  login "CHOICE=1 bash $kit/run.sh" > "$work/out.txt" 2>&1 || { tail -15 "$work/out.txt" | indent "$step"; fail "setup: the systemd service"; }
  root sed -i "1i raise SystemExit(1)" "$app/main.py"; root systemctl restart traffic-ai-api; sleep 12
  ! health >/dev/null || fail "setup: the broken code answers"
  kit_run rollback || fail "rollback ended with an error"
  wait_health 120; same_code || fail "rollback left other code than before the update"
  sleep 15; local n; n="$(root pgrep -c -u "$user" -f "^[^ ]*python3 main.py")"
  [ "$n" = 1 ] || fail "$n API programs run"
  [ "$(root systemctl is-active traffic-ai-api)" = active ] || fail "the service does not run the API"
}
sudo_once() {
  login "sudo bash $kit/run.sh check" > "$work/out.txt" 2>&1; grep -E 'Why|STOPPED|READY' "$work/out.txt" | indent "with sudo"
  kit_run check && said ">>> READY" || fail "after one sudo the normal user gets no further"
}
slow_start() {  # both versions need 125 s more than usual before they open the port
  root sh -c "echo \"import time; time.sleep(125 if open('/proc/self/cmdline').read().endswith('main.py\\\\0') else 0)\" > $site_packages/rehearsal_slow.pth"
  kit_run apply; local rc=$? n
  sleep 180  # a second program that was started may only now open the port
  n="$(root pgrep -c -u "$user" -f '^[^ ]*python3 main.py')"
  [ "$n" = 1 ] || fail "$n API programs run"
  if [ $rc = 0 ]; then on_new; new_code_answers || fail "DONE, but the old code answers"
  else said "ROLLED BACK" || fail "neither DONE nor ROLLED BACK"; ! new_code_answers || fail "ROLLED BACK, but the new code answers"; fi
}
started_by_cron() {
  login "echo '@reboot cd $app && .venv/bin/python3 main.py >> $old/logs/api-native.log 2>&1' | crontab -" || fail "setup: crontab"
  power_cycle; wait_health 300 || fail "setup: cron did not start the API"
  root sh -c 'grep -q cron.service /proc/$(pgrep -o -f "python3 main.py")/cgroup' || fail "setup: the API is not in cron.service"
  kit_run check && said ">>> READY" || fail "check refuses an API that cron started"
  apply_ok; rollback_ok
}
disk_full() {  # / is full; only the kit's folder is on it here, so that is what gets a full disk of its own
  root bash -c 'd="${1%/kit}"; mv "$d" /srv/kit && mkdir "$d" && mount -t tmpfs -o size="$(($(du -sk /srv/kit | cut -f1) + 2048))k,mode=755" none "$d" && cp -a /srv/kit/. "$d/" && rm -rf /srv/kit \
    && chown "$2:$2" "$d" && head -c 1G /dev/zero > "$d/full"; [ "$(df -Pk "$d" | tail -1 | tr -s " " | cut -d" " -f4)" = 0 ]' _ "$kit" "$user" 2>/dev/null || fail "setup: the full disk"
  local before; before="$(pid)"
  kit_run check && fail "check says READY on a full disk"
  grep -qiE 'disk|space' "$work/out.txt" || fail "check does not name the disk"
  timeout 300 docker exec "$ctr" ssh -q "$user@127.0.0.1" "bash $kit/run.sh apply" < /dev/null > "$work/out.txt" 2>&1; local rc=$?; tail -12 "$work/out.txt" | indent "$step"
  [ $rc != 0 ] || fail "apply says OK on a full disk"
  [ $rc != 124 ] || fail "apply on a full disk hangs: nothing after 5 minutes"
  [ "$(pid)" = "$before" ] && code_files | cmp -s - "$work/code.before" || fail "apply changed something on a full disk"
}

surprise() {  # $1 name in the log, $2 what to do
  local gap="${1#gap-}"; gap="${gap%%-*}"
  ( step="$1" steps=""; fresh_server; "$2"; passed ) > "$work/surprise.txt" 2>&1
  case " $known_gaps " in *" $gap "*)
    # Only the kit's own failure is known; a server that could not be set up is always a FAIL.
    sed -i.bak "/^FAIL [^:]*: setup: /!s/^FAIL /KNOWN-GAP /" "$work/surprise.txt"
    ! grep -q "^PASS " "$work/surprise.txt" || echo "  gap $gap is in known_gaps, but this passed: take it out when all scenarios of gap $gap pass" ;;
  esac
  cat "$work/surprise.txt"
}
surprise gap-2-api-down-on-arrival down_on_arrival
surprise gap-2-reboot-after-done reboot_after_done
surprise gap-2-reboot-in-the-middle-of-apply reboot_in_apply
surprise gap-4-terminal-killed-in-plan-with-systemd-chosen terminal_killed_in_plan
surprise gap-6-sudo-once-then-the-normal-user sudo_once
surprise gap-8-start-takes-over-120-s slow_start
surprise gap-9-api-started-by-cron started_by_cron
surprise gap-10-apply-killed-while-the-api-is-stopped killed_apply
surprise gap-13-rollback-while-the-service-crashes rollback_while_the_service_crashes
surprise disk-full disk_full
echo "SURPRISES DONE"
