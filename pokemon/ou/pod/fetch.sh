#!/usr/bin/env zsh
# fetch.sh OUT [TIMES]   Brings logs and saves home every five minutes. When the plan is done and every run's last save is here, the machine
# stops itself. No storage is rented, so nothing is billed after that. Deleting it is a separate step.
cd ${STATE:?as for rent.sh} && read host port < pod.at && mkdir -p $1 || exit 1
ssh=(ssh -i $PWD/key -o IdentitiesOnly=yes -o IdentityAgent=none -o UserKnownHostsFile=$PWD/known -o LogLevel=ERROR -o ConnectTimeout=10)
for i in {1..${2:-40}}; do
  # Only the newest save of each run.
  timeout 120 $ssh -p $port root@$host 'cd /root/t && tar -czf - out.txt run-*.txt run-*/log.jsonl run-*/settings.json $(for d in run-*/; do ls $d/net-*.pt | tail -n 1; done) run-*/latest.pt 2>/dev/null' </dev/null > $1/new.tgz
  tar -xzf $1/new.tgz -C $1 2>/dev/null
  if grep -q '^all done' $1/out.txt; then
    runs=($1/run-*/log.jsonl) saves=($1/run-*/latest.pt); echo "done, ${#saves} of ${#runs} runs home"
    [ ${#saves} = ${#runs} ] && timeout 30 $ssh -p $port root@$host 'export $(tr "\0" "\n" < /proc/1/environ | grep -E "^RUNPOD_(API_KEY|POD_ID)="); runpodctl stop pod $RUNPOD_POD_ID 2>&1 | tail -n 1' </dev/null
    break
  fi
  sleep 290
done
tail -n 40 $1/out.txt | cut -c1-260
