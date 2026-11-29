#!/bin/bash
# sinh_o 15/11: tai AMI (CC BY 4.0) headset-mix + Array1-01 cung buoi hop. Bo series TS3003 (tap khoa v1). Mirror tra 403 ngau nhien -> thu lai.
cd "$(dirname "$0")/../../../../data/ami_hai_micro/raw" || exit 1
U=https://groups.inf.ed.ac.uk/ami/AMICorpusMirror/amicorpus
for m in ES2004a ES2006a ES2007a ES2008a IS1000a ES2016a IS1004a ES2009a ES2013a ES2011a ES2012a IS1003a ES2014a ES2015a; do
  for c in Mix-Headset Array1-01; do
    f=$m.$c.wav; [ -s "$f" ] && continue
    for k in $(seq 1 15); do
      timeout 600 curl -sf -o "$f.part" "$U/$m/audio/$f" && mv "$f.part" "$f" && break
      rm -f "$f.part"; sleep $((3 + k * 2))
    done
    [ -s "$f" ] && echo "ok $f" || echo "FAIL $f"
  done
done
echo xong
