#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${ROOT}/simulation/build"
mkdir -p "${BUILD_DIR}"

RTL_RX="${ROOT}/rtl/communication/uart_rx.v"
RTL_TX="${ROOT}/rtl/communication/uart_tx.v"
RTL_TOP="${ROOT}/rtl/top/uart_echo_top.v"
TB_DIR="${ROOT}/simulation/testbench"

run_test() {
    local name="$1"
    shift
    echo
    echo "===== ${name} ====="
    iverilog -g2012 -Wall -o "${BUILD_DIR}/${name}.out" "$@"
    vvp "${BUILD_DIR}/${name}.out"
}

run_test tb_uart_rx "${RTL_RX}" "${TB_DIR}/tb_uart_rx.v"
run_test tb_uart_tx "${RTL_TX}" "${TB_DIR}/tb_uart_tx.v"
run_test tb_uart_echo "${RTL_RX}" "${RTL_TX}" "${RTL_TOP}" "${TB_DIR}/tb_uart_echo.v"

echo
echo "All UART simulations completed."
