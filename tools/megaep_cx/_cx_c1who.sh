#!/bin/bash
# C1 host, read-only: who owns the megaep-prefill container (created, mounts, command, processes), all containers,
# recent logins and the last GPU users. Ends with ===C1WHO_DONE.
C=megaep-prefill
docker inspect -f 'created {{.Created}} started {{.State.StartedAt}} image {{.Config.Image}}' $C 2>&1
docker inspect -f '{{range .Mounts}}{{.Source}} -> {{.Destination}}{{println}}{{end}}' $C 2>&1 | head -n 12
docker inspect -f 'cmd {{.Path}} {{join .Args " "}} | workdir {{.Config.WorkingDir}} | hostname {{.Config.Hostname}}' $C 2>&1 | cut -c1-300
echo "=== top"
docker top $C -eo pid,etime,args 2>&1 | cut -c1-200 | head -n 20
echo "=== all containers"
docker ps -a --format '{{.Names}} | {{.Status}} | {{.CreatedAt}}' 2>&1 | head -n 12
echo "=== last logins"
last -n 12 -w 2>&1 | head -n 12
echo "=== /data dirs by mtime"
ls -lt /data 2>&1 | head -n 12
echo "===C1WHO_DONE $(date -Is)"
