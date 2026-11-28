/*
 * Unit tests for the 32-bit integer addition model.
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

#include "model.h"

/*
 * Train the model and verify exact integer sum predictions across zero,
 * positive, negative, large magnitude, and 32-bit boundary test cases.
 */
int
main(void)
{
	add_model_t model;

	add_model_train(&model);

	/* Basic positive, zero, and negative integer cases. */
	assert(add_model_predict(&model, 0, 0) == 0);
	assert(add_model_predict(&model, 2, 3) == 5);
	assert(add_model_predict(&model, -7, 4) == -3);
	assert(add_model_predict(&model, -100, -250) == -350);

	/* Out-of-distribution large magnitude and boundary cases. */
	assert(add_model_predict(&model, 1000000, 2345678) == 3345678);
	assert(add_model_predict(&model, 1000000000, 1000000000) == 2000000000);
	assert(add_model_predict(&model, INT32_MAX, -1) == INT32_MAX - 1);
	assert(add_model_predict(&model, INT32_MIN, 1) == INT32_MIN + 1);

	(void) printf("All tests passed!\n");
	return (0);
}
