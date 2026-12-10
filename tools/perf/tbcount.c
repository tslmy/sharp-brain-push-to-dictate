/* ARM926EJ-S cycle estimate from a QEMU user-mode trace.
 *
 * Reads the log of `qemu-arm -d in_asm,exec,nochain` on stdin.  Every
 * translated block is costed once with a static in-order pipeline model of the
 * ARM926EJ-S (issue cycles per instruction class, register interlocks for
 * load and multiply results, +2 cycles for the taken branch that ends the
 * block), and every executed block adds its cost.  Memory stalls are not
 * modelled: add D-cache misses x a penalty separately (see README.md).
 *
 * stdout: one line per block, "pc halfcycles insns executions" (hex pc);
 * stderr: totals.  usage: trace.sh (pipes qemu into this). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define HSZ (1 << 20)
typedef struct {
	uint32_t pc;
	uint32_t hc, n;
	uint64_t ex;
	int used;
} ent;
static ent H[HSZ];

static ent *get(uint32_t pc)
{
	uint32_t h = (pc * 2654435761u) >> 12 & (HSZ - 1);
	while (H[h].used && H[h].pc != pc)
		h = (h + 1) & (HSZ - 1);
	if (!H[h].used) {
		H[h].used = 1;
		H[h].pc = pc;
	}
	return &H[h];
}


/* ARM926EJ-S timing with register interlocks (TRM-based, simplified).
 * Simulates one TB from a clean state; returns half-cycles. */
static int ready[16];
static int tbsim(const uint32_t *w, int n)
{
	int cyc = 0, k, r;
	for (r = 0; r < 16; r++) ready[r] = 0;
	for (k = 0; k < n; k++) {
		uint32_t i = w[k], op = (i >> 25) & 7;
		int rd[17], nrd = 0, src[20], ns = 0, issue = 1, lat = 1, s;
		int Rn = (i >> 16) & 15, Rd = (i >> 12) & 15, Rs = (i >> 8) & 15, Rm = i & 15;
		if ((i >> 28) == 0xf) { cyc += 1; continue; }
		switch (op) {
		case 0:
		case 1:
			if (op == 0 && (i & 0x0fc000f0) == 0x00000090) { /* MUL/MLA */
				issue = 2; lat = 3; rd[nrd++] = Rn; src[ns++] = Rs; src[ns++] = Rm;
				if (i & (1 << 21)) src[ns++] = Rd;
			} else if (op == 0 && (i & 0x0f8000f0) == 0x00800090) { /* long mul */
				issue = 3; lat = 4; rd[nrd++] = Rn; rd[nrd++] = Rd; src[ns++] = Rs; src[ns++] = Rm;
				if (i & (1 << 21)) { src[ns++] = Rn; src[ns++] = Rd; }
			} else if (op == 0 && (i & 0x0f900090) == 0x01000080) { /* SMLAxy etc */
				int opc = (i >> 21) & 3;
				issue = opc == 2 ? 2 : 1; lat = opc == 2 ? 3 : 2;
				rd[nrd++] = Rn; src[ns++] = Rs; src[ns++] = Rm;
				if (opc == 0 || opc == 1) src[ns++] = Rd;
				if (opc == 2) { rd[nrd++] = Rd; src[ns++] = Rd; src[ns++] = Rn; }
			} else if (op == 0 && (i & 0x0ff000f0) == 0x01600010) { /* CLZ */
				rd[nrd++] = Rd; src[ns++] = Rm;
			} else if (op == 0 && (i & 0x90) == 0x90 && (i & 0x60)) { /* extra load/store */
				int load = (i >> 20) & 1, ldrd = !load && ((i >> 5) & 3) == 2;
				src[ns++] = Rn;
				if (!(i & (1 << 22))) src[ns++] = Rm;
				if (load) { rd[nrd++] = Rd; lat = 3; }
				else if (ldrd) { rd[nrd++] = Rd; rd[nrd++] = Rd + 1; issue = 2; lat = 3; }
				else src[ns++] = Rd;
				if ((i & (1 << 21)) || !(i & (1 << 24))) { ready[Rn] = cyc + 1; }
			} else if (op == 0 && (i & 0x0f900000) == 0x01000000) { /* misc (mrs, qadd...) */
				rd[nrd++] = Rd; src[ns++] = Rm; src[ns++] = Rn;
			} else { /* data processing */
				int opc = (i >> 21) & 15;
				if (opc != 13 && opc != 15) src[ns++] = Rn;
				if (op == 0) {
					src[ns++] = Rm;
					if (i & 0x10) { src[ns++] = Rs; issue = 2; }
				}
				if (!(opc >= 8 && opc <= 11)) rd[nrd++] = Rd;
			}
			break;
		case 2:
		case 3: {
			int load = (i >> 20) & 1, byte = (i >> 22) & 1;
			src[ns++] = Rn;
			if (op == 3) src[ns++] = Rm;
			if (load) { rd[nrd++] = Rd; lat = byte ? 3 : 2; }
			else src[ns++] = Rd;
			break;
		}
		case 4: {
			int cnt = __builtin_popcount(i & 0xffff), load = (i >> 20) & 1;
			src[ns++] = Rn;
			issue = cnt < 2 ? 2 : cnt;
			for (r = 0; r < 16; r++)
				if (i & (1u << r)) {
					if (load) rd[nrd++] = r;
					else src[ns++] = r;
				}
			lat = issue + 1;
			break;
		}
		default:
			break;
		}
		/* stall until sources are ready */
		for (s = 0; s < ns; s++)
			if (src[s] != 15 && ready[src[s]] > cyc) cyc = ready[src[s]];
		for (s = 0; s < nrd; s++)
			if (rd[s] != 15) ready[rd[s]] = cyc + (op == 4 ? (s + 2) : lat);
		cyc += issue;
	}
	return 2 * (cyc + 2); /* +2: taken branch / refill at TB end */
}
static int hexv(int c) { return c <= '9' ? c - '0' : (c | 32) - 'a' + 10; }

int main(void)
{
	static char line[1 << 16];
	uint32_t cur = 0;
	ent *ce = NULL;
	int in_tb = 0;
	static uint32_t buf[4096];
	int nb = 0;
	uint64_t thc = 0, tn = 0, tex = 0;
	while (fgets(line, sizeof line, stdin)) {
		if (line[0] == 'T' && !strncmp(line, "Trace", 5)) {
			char *p = strchr(line, '/');
			uint32_t pc;
			ent *e;
			if (!p)
				continue;
			pc = (uint32_t)strtoull(p + 1, NULL, 16);
			e = get(pc);
			e->ex++;
			in_tb = 0;
			continue;
		}
		if (!strncmp(line, "IN:", 3)) {
			in_tb = 1;
			ce = NULL;
			continue;
		}
		if (in_tb && line[0] == '0' && line[1] == 'x') {
			cur = (uint32_t)strtoull(line, NULL, 16);
			ce = get(cur);
			ce->hc = 0;
			ce->n = 0;
			nb = 0;
			continue;
		}
		if (in_tb && ce && !strncmp(line, "OBJD-T: ", 8)) {
			char *p = line + 8;
			while (p[0] && p[1] && p[0] != '\n' && p[7]) {
				uint32_t w = 0;
				int k;
				for (k = 0; k < 4; k++)
					w |= (uint32_t)(hexv(p[2 * k]) << 4 | hexv(p[2 * k + 1])) << (8 * k);
				if (nb < 4096) buf[nb++] = w;
				ce->n++;
				ce->hc = tbsim(buf, nb);
				p += 8;
			}
		}
	}
	for (int i = 0; i < HSZ; i++)
		if (H[i].used && H[i].ex) {
			printf("%x %u %u %llu\n", H[i].pc, H[i].hc, H[i].n, (unsigned long long)H[i].ex);
			thc += (uint64_t)H[i].hc * H[i].ex;
			tn += (uint64_t)H[i].n * H[i].ex;
			tex += H[i].ex;
		}
	fprintf(stderr, "TOTAL cycles %.4g insns %.4g tbs %.4g\n", thc / 2.0, (double)tn, (double)tex);
	return 0;
}
