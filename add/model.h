/*
 * Public interface for the linear addition model.
 *
 * The model learns to approximate f(a, b) = a + b for 32-bit signed integers
 * using batch gradient descent over a linear hypothesis of the form:
 *
 *	y_hat = w1 * a + w2 * b + bias
 */

#ifndef ADD_MODEL_H
#define	ADD_MODEL_H

#include <stdint.h>

typedef struct add_model {
	double	w1;
	double	w2;
	double	bias;
} add_model_t;

extern void add_model_train(add_model_t *model);
extern int32_t add_model_predict(const add_model_t *model, int32_t a,
    int32_t b);

#endif /* ADD_MODEL_H */
