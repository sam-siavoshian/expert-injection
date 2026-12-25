#!/bin/bash
# frees disk: removes model weight blobs downloaded by this pilot once they are >20 s old (already loaded in RAM)
cd /home/user/expert-injection/pilots/census
while pgrep -f "python extract.py" > /dev/null; do
  find hf_tmp/blobs -type f -size +100M -not -name "*.incomplete" -not -newermt "-20 seconds" -delete 2>/dev/null
  find /root/.cache/huggingface/hub/blobs -type f -size +100M -newer out/pool.json -not -name "*.incomplete" -not -newermt "-20 seconds" -delete 2>/dev/null
  sleep 5
done
find hf_tmp/blobs -type f -size +100M -delete 2>/dev/null
find /root/.cache/huggingface/hub/blobs -type f -size +100M -newer out/pool.json -delete 2>/dev/null
