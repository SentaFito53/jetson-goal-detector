# Connection settings for the numbered scripts on the Mac. The logins are in hosts.sh (see hosts.example.sh).
. "$(dirname "${BASH_SOURCE[0]}")/hosts.sh"
SSH_PC="ssh -i $HOME/.ssh/lab_pc -o IdentitiesOnly=yes -o ServerAliveInterval=30 -o ConnectTimeout=15"
SSH_JETSON="ssh -i $HOME/.ssh/jetson_nano -o IdentitiesOnly=yes -o ServerAliveInterval=30 -o ConnectTimeout=15 -o HostKeyAlias=192.168.10.2"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
W=goal-detector-training
