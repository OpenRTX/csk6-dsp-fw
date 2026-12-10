/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * SPDX-FileCopyrightText: 2026 EA5JQP
 */
/*
 * NPU (LUNA) smoke test for the CSK6 (c62) CP.
 *
 * Runs three LUNA operations on the NPU and checks them against a CPU
 * reference. No XOS: main() runs the tests once and then spins.
 *
 * LUNA operands and command blocks must be in HiFi4 Data RAM 1 (0x5FE00000+),
 * so every buffer is in .sharedmem.bss (see boards/c62/c62_dsp.ld).
 *
 * Output (printed once per second by the ARM firmware as prime=/mac=):
 *   DIAG0  0x9900000N  stage N reached (1 main, 2 clock/reset, 3 luna_init,
 *                      4 add, 5 dot, 6 matmul)
 *          0x900D00MM  finished, all three tests passed (MM = pass mask = 07)
 *          0xBAD000MM  finished, MM = pass mask (bit0 add, bit1 dot, bit2 mm)
 *   DIAG1  NPU ID/version register 0x4A1000A0 (read after luna_init)
 * Full results: struct npu_report at 0x60700040, mirrored at AP 0x280BF040
 * (J-Link: mem32 0x280BF040, 10).
 *
 * If DIAG0 sticks at 0x9900000N, the NPU never finished stage N.
 */
#include <stdint.h>
#include <string.h>

#include "ClockManager.h"
#include "c62_diag.h"
#include "luna.h"
#include "luna_basic_math.h"
#include "luna_matrix_math.h"

#define NPU_ID_REG   0x4A1000A0u
#define REPORT_ADDR  0x60700040u

#define NPU_DATA __attribute__((section(".sharedmem.bss"), aligned(32)))

#define VEC_N   64
#define MM_ROW  4
#define MM_COL  32
#define MM_COL2 16
#define MM_SHIFT 4

static NPU_DATA int8_t va[VEC_N], vb[VEC_N], vsum[VEC_N];
static NPU_DATA int32_t vdot[8];
static NPU_DATA int8_t ma[MM_ROW * MM_COL], mb[MM_COL * MM_COL2];
static NPU_DATA int8_t mout[MM_ROW * MM_COL2];

struct npu_report {
	uint32_t magic;          /* 0x4E505531 "NPU1" */
	uint32_t clk_enabled;
	uint32_t npu_freq;
	uint32_t npu_id;
	int32_t  add_ret;
	uint32_t add_bad;
	int32_t  dot_ret;
	int32_t  dot_npu;
	int32_t  dot_cpu;
	int32_t  mm_ret;
	uint32_t mm_bad;         /* elements off by more than 1 */
	uint32_t mm_exact;       /* elements equal to the CPU result */
	uint32_t mm_cycles_npu;
	uint32_t mm_cycles_cpu;
	uint32_t luna_ver;
	uint32_t done;
};

/* libluna calls printf() on error paths. The min-rt libc printf may end in a
 * simulator call, which traps on hardware, so swallow it. */
int printf(const char *fmt, ...)
{
	(void)fmt;
	return 0;
}

static inline uint32_t ccount(void)
{
	uint32_t c;
	__asm__ volatile("rsr.ccount %0" : "=a"(c));
	return c;
}

/* Write the report back from the cache and mirror it into Data RAM 1
 * (c62_diag.h: AP 0x280BF040..), which, unlike PSRAM, is readable over SWD. */
static void report_flush(volatile struct npu_report *r)
{
	for (uint32_t a = REPORT_ADDR; a < REPORT_ADDR + sizeof(*r); a += 4)
		c62_diag_write(a, *(volatile uint32_t *)a);
}

static int8_t sat8(int32_t v)
{
	return v > 127 ? 127 : (v < -128 ? -128 : (int8_t)v);
}

int main(void)
{
	volatile struct npu_report *r = (volatile struct npu_report *)REPORT_ADDR;
	uint32_t pass = 0;

	memset((void *)r, 0, sizeof(*r));
	r->magic = 0x4E505531u;
	report_flush(r);
	c62_diag0(0x99000001u);

	/* Same as the vendor CP startup: NPU clock on, NPU out of reset */
	__HAL_CRM_NPU_CLK_ENABLE();
	if (IP_SYSCTRL->REG_SW_RESET_NPU.all)
		IP_SYSCTRL->REG_SW_RESET_NPU.all = 0;
	r->clk_enabled = HAL_CRM_NpuClkIsEnabled();
	r->npu_freq = CRM_GetNpuFreq();
	c62_diag0(0x99000002u);

	luna_init();
	r->npu_id = *(volatile uint32_t *)NPU_ID_REG;
	r->luna_ver = luna_version();
	report_flush(r);
	c62_diag1(r->npu_id);
	c62_diag0(0x99000003u);

	/* 1) vector add, q7 -> q7, no shift; values small so nothing saturates */
	for (int i = 0; i < VEC_N; i++) {
		va[i] = (int8_t)((i * 7) % 61 - 30);
		vb[i] = (int8_t)((i * 13) % 53 - 26);
		vsum[i] = 0x55;
	}
	r->add_ret = luna_add_q7_int8(va, vb, vsum, VEC_N, 0);
	for (int i = 0; i < VEC_N; i++)
		if (vsum[i] != sat8(va[i] + vb[i]))
			r->add_bad++;
	if (r->add_ret == 0 && r->add_bad == 0)
		pass |= 1;
	report_flush(r);
	c62_diag0(0x99000004u);

	/* 2) dot product, q7 -> int32, exact */
	int32_t ref = 0;
	for (int i = 0; i < VEC_N; i++)
		ref += va[i] * vb[i];
	vdot[0] = 0x55555555;
	r->dot_ret = luna_dot_prod_q7_int32(va, vb, vdot, VEC_N, 0);
	r->dot_npu = vdot[0];
	r->dot_cpu = ref;
	if (r->dot_ret == 0 && vdot[0] == ref)
		pass |= 2;
	report_flush(r);
	c62_diag0(0x99000005u);

	/* 3) matrix multiply (4x32) * (32x16), q7 -> q7, >> MM_SHIFT */
	for (int i = 0; i < MM_ROW * MM_COL; i++)
		ma[i] = (int8_t)((i * 5) % 23 - 11);
	for (int i = 0; i < MM_COL * MM_COL2; i++)
		mb[i] = (int8_t)((i * 3) % 19 - 9);
	memset(mout, 0x55, sizeof(mout));

	uint32_t t0 = ccount();
	r->mm_ret = luna_mat_mul_q7_int8(ma, mb, mout, MM_ROW, MM_COL, MM_COL2,
					 MM_SHIFT);
	uint32_t t1 = ccount();

	static int8_t cref[MM_ROW * MM_COL2];
	for (int i = 0; i < MM_ROW; i++)
		for (int j = 0; j < MM_COL2; j++) {
			int32_t acc = 0;
			for (int k = 0; k < MM_COL; k++)
				acc += ma[i * MM_COL + k] * mb[k * MM_COL2 + j];
			cref[i * MM_COL2 + j] = sat8(acc >> MM_SHIFT);
		}
	uint32_t t2 = ccount();

	for (int i = 0; i < MM_ROW * MM_COL2; i++) {
		int32_t d = mout[i] - cref[i];
		if (d == 0)
			r->mm_exact++;
		else if (d > 1 || d < -1)
			r->mm_bad++;
	}
	r->mm_cycles_npu = t1 - t0;
	r->mm_cycles_cpu = t2 - t1;
	if (r->mm_ret == 0 && r->mm_bad == 0)
		pass |= 4;
	r->done = 1;
	report_flush(r);
	c62_diag0(0x99000006u);

	c62_diag0((pass == 7 ? 0x900D0000u : 0xBAD00000u) | pass);
	for (;;)
		;
	return 0;
}
