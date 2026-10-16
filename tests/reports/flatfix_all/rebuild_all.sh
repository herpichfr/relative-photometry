#!/bin/bash
# PSF redo + DB load of all nights, then the ties and analyze
bash /ssdsto1/data/mnt/flatfix_all/psf_all.sh || exit 1
bash /mnt/sto01/T80S/reduced/multinight/run_full_rebuild_ties.sh || exit 1
echo "$(date '+%F %T') REBUILD_ALL_DONE"
