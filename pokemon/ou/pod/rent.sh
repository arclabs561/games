#!/usr/bin/env zsh
# rent.sh NAME MINUTES DOLLARS_AN_HOUR FOLDER THREADS   Rents one RTX 5090 in RunPod's own data centers, copies FOLDER there and starts its plan.
#
# FOLDER holds plan.json, teams.json, field.json, the folder `pokemon` of one commit, the saves the plan names, and engine.tar.gz:
# src/rust_env as gen3ai has it. The machine stops itself after MINUTES, whatever happens here. It is deleted again at once if it costs more than asked,
# has fewer than 12 processors, or cannot be reached.
# RUNPOD_KEY_REF is where 1Password keeps the key (op://VAULT/ITEM/FIELD). STATE is a folder for this machine's
# address and login, outside the repository. fetch.sh brings the results home.
set -u
name=$1 minutes=$2 most=$3 folder=$4 threads=$5 state=${STATE:?a private folder}
umask 077; mkdir -p $state; cd $state
# The key stays in this shell's memory and reaches curl through standard input.
key=$(op read "${RUNPOD_KEY_REF:?}") || { echo "no key"; exit 1; }
api() { printf 'header = "Authorization: Bearer %s"\nheader = "Content-Type: application/json"\n' "$key" | curl -sS -m 40 -K - -X $1 ${3:+-d} ${3:+@$3} "https://api.runpod.io/v2/$2"; }
[ -e key ] || ssh-keygen -q -t ed25519 -N '' -f key
ssh=(ssh -i $state/key -o IdentitiesOnly=yes -o IdentityAgent=none -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$state/known -o ConnectTimeout=8 -o LogLevel=ERROR)
drop() { api DELETE pods/$1; sleep 3; echo "machines left: $(api GET pods | jq -c '[(.pods // .)[]? | {id, status}]')"; }
for try in {1..14}; do
  python3 - "$name" $minutes "$(cat key.pub)" $((try % 2)) > pod.json <<'P'
import datetime as d, json, sys
stop = d.datetime.now(d.timezone.utc) + d.timedelta(minutes=int(sys.argv[2]))
gpu = dict(id="NVIDIA GeForce RTX 5090", count=1) | (dict(minVcpuCountPerGpu=24) if sys.argv[4] == "1" else {})
print(json.dumps(dict(name=sys.argv[1], image="runpod/pytorch:3.1.1-cu1320-torch291-ubuntu2404", cloud="SECURE", disk=30, ports=["22/tcp"], gpu=gpu,
                      env=dict(PUBLIC_KEY=sys.argv[3]), startSsh=True, stopAt=stop.strftime("%Y-%m-%dT%H:%M:%SZ"))))
P
  api POST pods pod.json > pod.out; id=$(jq -r '.id // empty' pod.out)
  [ -n "$id" ] && break; grep -q 'no longer any instances' pod.out || break; sleep 8
done
[ -n "$id" ] || { echo "not created: $(cut -c1-600 pod.out)"; exit 1; }
trap 'echo "interrupted: deleting"; drop $id; exit 1' INT TERM
jq -c '{id, status, cost, stopAt, cloud, dataCenterId, gpu}' pod.out
[ "$(jq --argjson m $most '(.cost // 99) <= $m' pod.out)" = true ] || { echo "costs more than $most"; drop $id; exit 1; }
[ "$(jq '(.gpu.vcpuCount // 0) >= 12' pod.out)" = true ] || { echo "too few processors"; drop $id; exit 1; }
for i in {1..60}; do
  api GET pods/$id > now.json; host=$(jq -r '.ssh.direct.host // empty' now.json) port=$(jq -r '.ssh.direct.port // empty' now.json)
  [ -n "$host" ] && $ssh -p $port root@$host true 2>/dev/null </dev/null && break
  host=; sleep 4
done
[ -n "$host" ] || { echo "no connection"; drop $id; exit 1; }
echo "$host $port" > pod.at; echo $id > pod.id
COPYFILE_DISABLE=1 tar --no-xattrs -czf - -C $folder . | $ssh -p $port root@$host 'mkdir -p /root/t && tar -xzf - -C /root/t' || { echo "copy failed"; drop $id; exit 1; }
$ssh -p $port root@$host "cd /root/t && nohup bash pokemon/ou/pod/start.sh $threads > out.txt 2>&1 < /dev/null & sleep 1; echo started" </dev/null
