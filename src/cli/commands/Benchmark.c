#include "../../../headers/cli/Commands.h"
#include "../../../headers/cli/Common.h"
#include "../../../headers/dataset/TestUtils.h"
#include "../../../AIHeader.h"
#include <stdio.h>

int cmdBenchmark(const CommandArgs *args) {
    printf("=== BENCHMARK MODE ===\n\n");
    Arena *perm = arenaInit(16 * MB);
    Arena *scratch = arenaInit(4 * MB);
    Dataset *ds = NULL;
    int result = 1;
    if (!perm || !scratch) { fprintf(stderr, "Error: Could not allocate memory\n"); goto cleanup; }

    ds = openDataset(args);
    if (!ds) goto cleanup;
    printf("Model type: %s\n", modelTypeName(args->modelType));
    printf("Repetitions: %d\n\n", args->benchmarkReps);

    result = runBenchmark(ds, perm, scratch, args->benchmarkReps, args->modelType);
    if (result == 0) printf("\nBenchmark complete!\n");

cleanup:
    datasetFree(ds);
    arenaFree(perm);
    arenaFree(scratch);
    return result;
}
