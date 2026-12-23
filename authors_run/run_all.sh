#!/bin/sh
# Runs the authors' scripts unchanged: 12 domain pairs x 10 seeds
for s in caltech dslr webcam amazon; do for t in caltech dslr webcam amazon; do [ $s = $t ] && continue
  for rs in 0 1 2 3 4 5 6 7 8 9; do
    echo "== DA $s $t $rs"; python3 -W ignore domain_adapt.py --src $s --tgt $t --rs $rs 2>/dev/null | grep -E "Proj|Accuracy"
    echo "== RT $s $t $rs"; python3 -W ignore retrieval.py --src $s --tgt $t --rs $rs 2>/dev/null | grep -E "P@"
  done; done; done
echo DONE
