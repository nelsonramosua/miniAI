/**
 * @file
 * @brief Seeds for rand().
 */
#ifndef RANDOM_H
#define RANDOM_H

/** Sets a fixed seed, so that runs can be repeated. */
void set_random_seed(unsigned int seed);
/** Seeds from the clock, in seconds. */
void randomize();

#endif