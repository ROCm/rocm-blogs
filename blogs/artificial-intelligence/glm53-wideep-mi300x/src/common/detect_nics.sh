# Sourced by the serve scripts. Finds this node's RDMA data NICs and exports:
#   RDMA_NICS     comma-separated device list for MORI_RDMA_DEVICES and NCCL_IB_HCA
#   IB_GID_INDEX  RoCEv2 GID index (IPv4-mapped)
#   NIC_COUNT     number of NICs in RDMA_NICS
# Keeps ACTIVE ports with a RoCEv2 IPv4-mapped GID and skips the NIC behind $NET_IFACE.
# Uses the first $EXPECTED_NICS devices and fails if fewer are found.

RDMA_NICS=""; IB_GID_INDEX=""; NIC_COUNT=0
for p in /sys/class/infiniband/*/ports/*; do
  grep -q ACTIVE "$p/state" 2>/dev/null || continue
  for g in "$p"/gids/*; do
    i=$(basename "$g")
    [ "$(cat "$p/gid_attrs/types/$i" 2>/dev/null)" = "RoCE v2" ] || continue
    grep -q ':ffff:' "$g" 2>/dev/null || continue
    nd=$(cat "$p/gid_attrs/ndevs/$i" 2>/dev/null)
    [ -n "$nd" ] && [ "$nd" != "$NET_IFACE" ] || continue
    [ "$NIC_COUNT" -lt "${EXPECTED_NICS:-8}" ] || break 2
    RDMA_NICS="$RDMA_NICS${RDMA_NICS:+,}$(basename "$(dirname "$(dirname "$p")")")"
    IB_GID_INDEX=${IB_GID_INDEX:-$i}
    NIC_COUNT=$((NIC_COUNT + 1))
    break
  done
done
echo "RDMA NICs: count=$NIC_COUNT devices=$RDMA_NICS gid_index=$IB_GID_INDEX control_iface=$NET_IFACE"
if [ "$NIC_COUNT" -ne "${EXPECTED_NICS:-8}" ]; then
  echo "ERROR: found $NIC_COUNT RDMA NICs, expected ${EXPECTED_NICS:-8}. Fix the fabric before launching." >&2
  return 1 2>/dev/null || exit 1
fi
export RDMA_NICS IB_GID_INDEX NIC_COUNT
