#ifndef TESTS_H
#define TESTS_H

// Run all unit test suites. Returns number of failed tests (0 = all passed).
int runAllTests(void);

// CoreTests.c: memory, matrices and activation functions
int testArena(void);
int testTensor(void);
int testGrad(void);
int testShuffle(void);

// ModelTests.c: networks for single letters: structure, layers, gradients, optimizers and model files
int testModel(void);
int testModelInterface(void);
int testCNNModel(void);
int testCNNInterface(void);
int testHogModel(void);
int testGradientCheck(void);
int testLayers(void);
int testOptimizers(void);
int testModelFile(void);

// DatasetTests.c: splits by font, metrics and training with a validation set
int testDatasetSplit(void);
int testTrainingCheckpoint(void);

// ImageTests.c: from an image to separate letters
int testImagePreprocess(void);
int testImageLoading(void);
int testLineLayout(void);
int testContrast(void);
int testScreenText(void);
int testWordContext(void);

// LineReaderTests.c: reading whole lines: CTC, layers, line images, places on the image and training
int testCtc(void);
int testLineLayers(void);
int testTextEncoding(void);
int testLookalikes(void);
int testLoneShapes(void);
int testLineImages(void);
int testReadLines(void);
int testTrainLines(void);
int testTurnedPages(void);
int testSmallModelFile(void);
int testSearchablePdf(void);

// LanguageTests.c: known words and the language model
int testWords(void);
int testLanguage(void);

// PageTests.c: finding text on screens and on photographed sheets
int testScreenPieces(void);
int testFadedSheets(void);
int testPhotographedPage(void);

#endif // TESTS_H
