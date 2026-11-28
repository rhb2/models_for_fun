/*
 * Implementation of the linear addition model.
 *
 * Weights are stored in double-precision floating point so gradient descent
 * can converge smoothly, and predictions are rounded back to 32-bit signed
 * integers.
 */

#include <math.h>
#include <stdlib.h>

#include "model.h"

/*
 * Train the linear model to learn integer addition via batch gradient descent.
 *
 * The weights (w1, w2) and bias are initialized to pseudo-random values in
 * [-1.0, 1.0] using a fixed seed for reproducibility. Training iterates over
 * the full grid of integer pairs (a, b) in [-range, range] x [-range, range]
 * and minimizes mean squared error (MSE) with respect to the exact sum a + b:
 *
 *	L = (1 / N) * sum((w1 * a + w2 * b + bias - (a + b))^2)
 *
 * On each epoch, the exact analytical gradients of L with respect to w1, w2,
 * and bias are accumulated across all pairs and applied using a constant
 * learning rate. Because the loss surface is strictly convex and symmetric
 * around the origin, the parameters converge to w1 = 1.0, w2 = 1.0, and
 * bias = 0.0 to within floating-point machine precision.
 */
void
add_model_train(add_model_t *model)
{
	const double lr = 0.04;
	const int epochs = 500;
	const int range = 5;
	const int count = (2 * range + 1) * (2 * range + 1);
	const double scale = 2.0 / count;
	int epoch;
	int a;
	int b;

	/* Seed PRNG deterministically and initialize parameters in [-1, 1]. */
	srand(42);
	model->w1 = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
	model->w2 = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
	model->bias = ((double)rand() / RAND_MAX) * 2.0 - 1.0;

	for (epoch = 0; epoch < epochs; epoch++) {
		double grad_w1 = 0.0;
		double grad_w2 = 0.0;
		double grad_b = 0.0;

		/* Accumulate MSE gradients across all training pairs. */
		for (a = -range; a <= range; a++) {
			for (b = -range; b <= range; b++) {
				double pred;
				double err;

				pred = model->w1 * a + model->w2 * b +
				    model->bias;
				err = pred - (a + b);

				grad_w1 += err * a;
				grad_w2 += err * b;
				grad_b += err;
			}
		}

		/* Step parameters down the negative gradient. */
		model->w1 -= lr * scale * grad_w1;
		model->w2 -= lr * scale * grad_w2;
		model->bias -= lr * scale * grad_b;
	}
}

/*
 * Predict the sum of two 32-bit signed integers using the trained model.
 *
 * Both operands are promoted to IEEE-754 double precision, which represents
 * every 32-bit signed integer exactly (53 bits of significand). The linear
 * combination w1 * a + w2 * b + bias is evaluated and rounded to the nearest
 * integer via llround(3M) before narrowing back to int32_t.
 */
int32_t
add_model_predict(const add_model_t *model, int32_t a, int32_t b)
{
	double pred;

	pred = model->w1 * (double)a + model->w2 * (double)b + model->bias;
	return ((int32_t)llround(pred));
}
