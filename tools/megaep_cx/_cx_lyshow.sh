#!/bin/bash
# GSHOW filter for cx_layer logs: the check, timing and stress lines only
grep -E '^(pre-flight|GPU plan|xsxp clocks|combine clocks|dispatch check|GEMM1 check|check:|T [0-9]+ |stress:|ABORT|queueing)' "$1"
