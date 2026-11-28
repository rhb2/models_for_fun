/*
 * Command-line driver for the 32-bit integer addition model.
 */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "model.h"

/*
 * Entry point for the addition model program.
 *
 * Trains a fresh add_model_t in memory and either predicts the sum of two
 * command-line integer arguments (when argc == 3) or enters a simple stdin
 * loop that reads pairs of 32-bit integers and prints their predicted sum.
 */
int
main(int argc, char **argv)
{
	add_model_t model;
	int32_t a;
	int32_t b;

	add_model_train(&model);

	/* Single-shot mode when two integer arguments are supplied. */
	if (argc == 3) {
		a = (int32_t)atoi(argv[1]);
		b = (int32_t)atoi(argv[2]);
		(void) printf("%d\n", add_model_predict(&model, a, b));
		return (0);
	}

	/* Interactive mode: print learned weights and read pairs from stdin. */
	(void) printf("Trained weights: w1=%.6f, w2=%.6f, bias=%.6f\n",
	    model.w1, model.w2, model.bias);
	(void) printf("Enter two integers (Ctrl+D to quit):\n");

	while (scanf("%d %d", &a, &b) == 2) {
		(void) printf("%d + %d = %d\n",
		    a, b, add_model_predict(&model, a, b));
	}

	return (0);
}
