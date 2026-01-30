#!/bin/bash
# Ensure sm_52 architecture is used for 980 Ti
# Used by pre-commit

exit_code=0

for f in "$@"; do
    if grep -q "nvcc" "$f" && ! grep -qE "(sm_52|compute_52)" "$f"; then
        echo "WARNING: $f contains nvcc but may not target sm_52 (GTX 980 Ti)"
        exit_code=1
    fi
done

exit $exit_code
