#!/bin/bash
# on the jump host: read each C node's ssh banner (8 s each) over bash's /dev/tcp, to tell a dead sshd from a login
# problem (nc with a closed stdin reads nothing, so it is not used)
for n in C1:19 C2:24 C5:17 C6:15 C7:23 C8:21 C9:27 C11:26 C12:22 C14:25 C15:13 C18:10; do
  ip=10.210.11.${n#*:}
  b=$(timeout 8 bash -c "exec 3<>/dev/tcp/$ip/22 && head -c 24 <&3" 2>/dev/null | tr -d '\r\n')
  echo "${n%%:*} $ip ${b:-NO_BANNER}"
done
echo "===BANNERS_DONE"
