// Runs every test. The tests are in the files beside this one, by what they check.

#include "../../headers/tests/Tests.h"
#include "../../headers/tests/TestFramework.h"

int runAllTests(void) {
    g_passed = 0;
    g_failed = 0;

    testArena();
    testTensor();
    testGrad();
    testShuffle();
    testModel();
    testModelInterface();
    testCNNModel();
    testCNNInterface();
    testImagePreprocess();
    testImageLoading();
    testDatasetSplit();
    testTrainingCheckpoint();
    testHogModel();
    testGradientCheck();
    testLayers();
    testOptimizers();
    testModelFile();
    testLineLayout();
    testContrast();
    testScreenText();
    testWordContext();
    testCtc();
    testLineLayers();
    testTextEncoding();
    testLookalikes();
    testWords();
    testLanguage();
    testLoneShapes();
    testLineImages();
    testTrainLines();
    testTurnedPages();
    testSmallModelFile();
    testSearchablePdf();
    testFadedSheets();
    testScreenPieces();
    testPhotographedPage();
    testReadLines();

    printf("\n========================================\n");
    printf("  Results: %d passed, %d failed\n", g_passed, g_failed);
    printf("========================================\n\n");

    return g_failed;
}

int main(void) {
    int failures = runAllTests();
    return failures > 0 ? 1 : 0;
}