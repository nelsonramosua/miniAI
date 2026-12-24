# Compiler and Flags
# Detect OS if not set
OS ?= $(shell uname -s)

# Prefer the system compiler by absolute path: a directory named "gcc" earlier
# in PATH (some cross toolchains have one) makes a bare "gcc" fail.
CC := $(firstword $(wildcard /usr/bin/gcc) gcc)
CFLAGS = -Wall -Wextra -I./headers -I./headers/core -I./headers/cli -I./headers/dataset \
	-I./headers/image -I./headers/utils -I./IO/external
CFLAGS += -O3 -march=native 
LIBS = -lm 

ifeq ($(OS),Darwin)
    # Apple's compiler comes without OpenMP: brew install libomp
    LIBOMP := $(firstword $(wildcard /opt/homebrew/opt/libomp /usr/local/opt/libomp))
    OPENMP_CFLAGS = -Xpreprocessor -fopenmp $(if $(LIBOMP),-I$(LIBOMP)/include)
    OPENMP_LDFLAGS = $(if $(LIBOMP),-L$(LIBOMP)/lib) -lomp
else
    OPENMP_CFLAGS = -fopenmp
    OPENMP_LDFLAGS = -lgomp
endif

CFLAGS += $(OPENMP_CFLAGS)

# Records which headers each file includes. Not in CFLAGS, which the command line can replace:
# files built before a header changed would then be linked with newer ones.
DEPFLAGS = -MMD -MP
LIBS += $(OPENMP_LDFLAGS)

# Directories
SRCDIR = src
IODIR = IO
OBJDIR = obj

# Source files - recursively find all .c files in src/
SRC_ROOT = miniAI.c
SRC_CLI = $(wildcard $(SRCDIR)/cli/*.c)
SRC_CLI_COMMANDS = $(wildcard $(SRCDIR)/cli/commands/*.c)
SRC_CORE = $(wildcard $(SRCDIR)/core/*.c) $(wildcard $(SRCDIR)/core/layers/*.c)
SRC_CORE_MODELS = $(wildcard $(SRCDIR)/core/models/*.c)
SRC_DATASET = $(wildcard $(SRCDIR)/dataset/*.c)
SRC_IMAGE = $(wildcard $(SRCDIR)/image/*.c)
SRC_UTILS = $(wildcard $(SRCDIR)/utils/*.c)
SRC_DATA = $(IODIR)/MemoryDatasets.c

# Test sources, for the unit-tests target only. They are NEVER compiled as part of OBJ_ALL.
TEST_SRCS = $(wildcard $(SRCDIR)/tests/*.c)

# Object files with directory structure preserved
OBJ_ROOT = $(OBJDIR)/miniAI.o
OBJ_CLI = $(patsubst $(SRCDIR)/cli/%.c, $(OBJDIR)/cli/%.o, $(SRC_CLI))
OBJ_CLI_COMMANDS = $(patsubst $(SRCDIR)/cli/commands/%.c, $(OBJDIR)/cli/commands/%.o, $(SRC_CLI_COMMANDS))
OBJ_CORE = $(patsubst $(SRCDIR)/core/%.c, $(OBJDIR)/core/%.o, $(SRC_CORE))
OBJ_CORE_MODELS = $(patsubst $(SRCDIR)/core/models/%.c, $(OBJDIR)/core/models/%.o, $(SRC_CORE_MODELS))
OBJ_DATASET = $(patsubst $(SRCDIR)/dataset/%.c, $(OBJDIR)/dataset/%.o, $(SRC_DATASET))
OBJ_IMAGE = $(patsubst $(SRCDIR)/image/%.c, $(OBJDIR)/image/%.o, $(SRC_IMAGE))
OBJ_UTILS = $(patsubst $(SRCDIR)/utils/%.c, $(OBJDIR)/utils/%.o, $(SRC_UTILS))
OBJ_DATA = $(OBJDIR)/MemoryDatasets.o

OBJ_ALL = $(OBJ_ROOT) $(OBJ_CLI) $(OBJ_CLI_COMMANDS) $(OBJ_CORE) $(OBJ_CORE_MODELS) $(OBJ_DATASET) $(OBJ_IMAGE) $(OBJ_UTILS) $(OBJ_DATA)

# Executables
TARGET = miniAI
TARGET_TESTS = miniAI_tests

# Default target
all: $(OBJDIR) $(TARGET)

# Create obj directory structure
$(OBJDIR):
	mkdir -p $(OBJDIR)
	mkdir -p $(OBJDIR)/cli
	mkdir -p $(OBJDIR)/cli/commands
	mkdir -p $(OBJDIR)/core
	mkdir -p $(OBJDIR)/core/models
	mkdir -p $(OBJDIR)/core/layers
	mkdir -p $(OBJDIR)/dataset
	mkdir -p $(OBJDIR)/image
	mkdir -p $(OBJDIR)/utils
	mkdir -p $(OBJDIR)/tests

# Everything is built again when the compiler or its flags change: files built without
# -fsanitize would otherwise be linked into a check for memory errors that checks nothing
$(OBJDIR)/flags: FORCE | $(OBJDIR)
	@echo '$(CC) $(CFLAGS)' | cmp -s - $@ || echo '$(CC) $(CFLAGS)' > $@
FORCE:
$(OBJ_ALL): $(OBJDIR)/flags

# Compile root source file
$(OBJDIR)/miniAI.o: miniAI.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile CLI source files
$(OBJDIR)/cli/%.o: $(SRCDIR)/cli/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile CLI command files
$(OBJDIR)/cli/commands/%.o: $(SRCDIR)/cli/commands/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile core source files
$(OBJDIR)/core/%.o: $(SRCDIR)/core/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile layers
$(OBJDIR)/core/layers/%.o: $(SRCDIR)/core/layers/%.c | $(OBJDIR)
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile core model files (FeedForward, CNN, etc.)
$(OBJDIR)/core/models/%.o: $(SRCDIR)/core/models/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile dataset source files
$(OBJDIR)/dataset/%.o: $(SRCDIR)/dataset/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile image processing source files
$(OBJDIR)/image/%.o: $(SRCDIR)/image/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile utils
$(OBJDIR)/utils/%.o: $(SRCDIR)/utils/%.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Compile data files
$(OBJDIR)/MemoryDatasets.o: $(IODIR)/MemoryDatasets.c | $(OBJDIR)
	$(CC) $(CFLAGS) $(DEPFLAGS) -c $< -o $@

# Link main executable
$(TARGET): $(OBJ_ALL)
	$(CC) $(CFLAGS) $^ -o $@ $(LDFLAGS) $(LIBS)
	@echo ""
	@echo "========================================"
	@echo "  miniAI built successfully!"
	@echo "========================================"
	@echo ""

# Build and run unit test binary
# Test sources are compiled directly in a single command.
unit-tests: $(OBJ_CORE) $(OBJ_CORE_MODELS) $(OBJ_DATASET) $(OBJ_IMAGE) $(OBJ_UTILS) | $(OBJDIR)
	@echo "Compiling and linking test binary..."
	$(CC) $(CFLAGS) $(TEST_SRCS) $(OBJ_CORE) $(OBJ_CORE_MODELS) $(OBJ_DATASET) $(OBJ_IMAGE) $(OBJ_UTILS) \
		-o $(TARGET_TESTS) $(LDFLAGS) $(LIBS)
	@echo ""
	@./$(TARGET_TESTS)
	@echo ""

# Run shortcuts
run: $(TARGET)
	@./$(TARGET) help

version: $(TARGET)
	@./$(TARGET) version

train: $(TARGET)
	@echo "Usage examples:"
	@echo "  make train-static    		- Train static alpha model on static alpha dataset"
	@echo "  make train-static-digits   - Train static digits model on static digits dataset"
	@echo "  make train-png       		- Train PNG alpha model on PNG alpha dataset"
	@echo "  make train-png-digits     	- Train PNG digits model on PNG digits dataset"
	@echo "  	# with any variation, pass resume to resume training. Pex:"
	@echo "	 make train-resume-static   - Resume training on alpha model on static alpha dataset"

train-static: $(TARGET)
	@./$(TARGET) train --dataset alpha --static

train-static-digits: $(TARGET)
	@./$(TARGET) train --dataset digits --static

train-png: $(TARGET)
	@./$(TARGET) train --data

train-png-digits: $(TARGET)
	@./$(TARGET) train --dataset digits --data

train-resume-static: $(TARGET)
	@./$(TARGET) train --dataset alpha --static --resume

train-resume-static-digits: $(TARGET)
	@./$(TARGET) train --dataset digits --static --resume

train-resume-png: $(TARGET)
	@./$(TARGET) train --data --resume

train-resume-png-digits: $(TARGET)
	@./$(TARGET) train --dataset digits --data --resume

test: $(TARGET)
	@echo "Usage examples:"
	@echo "  make test-static    		- Test static alpha model on static alpha dataset"
	@echo "  make test-static-digits    - Test static alpha model on static alpha dataset"
	@echo "  make test-png       		- Test PNG alpha model on PNG alpha dataset"
	@echo "  make test-png-digits       - Test PNG alpha model on PNG alpha dataset"
	@echo "  make test-image IMG=test.png      	  - test image with PNG alpha model"
	@echo "  make test-image-digits IMG=test.png  - test image with PNG digits model"

test-static: $(TARGET)
	@./$(TARGET) test --static

test-static-digits: $(TARGET)
	@./$(TARGET) test --static --dataset digits

test-png: $(TARGET)
	@./$(TARGET) test --data

test-png-digits: $(TARGET)
	@./$(TARGET) test --data --dataset digits

test-image: $(TARGET)
	@if [ -z "$(IMG)" ]; then \
		echo "Usage: make test-image IMG=<image.png>"; exit 1; \
	else \
		./$(TARGET) test --image $(IMG); \
	fi

test-image-digits: $(TARGET)
	@if [ -z "$(IMG)" ]; then \
		echo "Usage: make test-image-digits IMG=<image.png>"; exit 1; \
	else \
		./$(TARGET) test --image $(IMG) --dataset digits; \
	fi

# Accuracy on held-out fonts plus character error rate on phrases (SPLIT=val|test|train|all)
eval: $(TARGET)
	@./$(TARGET) eval --data --split $(or $(SPLIT),val)

benchmark: $(TARGET)
	@echo "Usage examples:"
	@echo "  make benchmark-static    		- Benchmark static alpha model on static alpha dataset"
	@echo "  make benchmark-static-digits   - Benchmark static digits model on static digits dataset"
	@echo "  make benchmark-png       		- Benchmark PNG alpha model on PNG alpha dataset"
	@echo "  make benchmark-png-digits     	- Benchmark PNG digits model on PNG digits dataset"
	@echo "  make benchmark-png REPS=5     	- Benchmark with N=5 repetitions"

benchmark-static: $(TARGET)
	@./$(TARGET) benchmark --static --reps $(or $(REPS),3)

benchmark-static-digits: $(TARGET)
	@./$(TARGET) benchmark --dataset digits --static --reps $(or $(REPS),3)

benchmark-png: $(TARGET)
	@./$(TARGET) benchmark --data --reps $(or $(REPS),3)

benchmark-png-digits: $(TARGET)
	@./$(TARGET) benchmark --dataset digits --data --reps $(or $(REPS),3)

recognize: $(TARGET)
	@echo "Usage: make recognize-phrase IMG=phrase.png [MODEL=IO/models/alpha_cnn_png.bin]"

recognize-phrase: $(TARGET)
	@./$(TARGET) recognize --model $(or $(MODEL),IO/models/alpha_cnn_png.bin) --image $(IMG)

# PNG datasets are not tracked in git: generate them, or download a release archive.
# Generated images depend on the fonts installed; see manifest.json in each folder.
PYTHON ?= python3
DATASET_SEED ?= 1
DATASET_VARIANTS ?= 1000
DATASET_ARCHIVE = miniai-dataset.tar.gz
DATASET_URL ?= https://github.com/nelsonramosua/miniAI/releases/latest/download
DATASET_DIRS = $(IODIR)/images/alphanumericPNG $(IODIR)/images/digitsPNG

# About 400 free fonts, 82 MB, saved in IO/fonts (list: tools/googleFonts.tsv)
fonts:
	$(PYTHON) tools/downloadFonts.py

dataset:
	@ls $(IODIR)/fonts/*.ttf >/dev/null 2>&1 || echo "Tip: run 'make fonts' first; with system fonts only, unseen fonts are read much worse."
	$(PYTHON) tools/generateCharsMultiFont.py --seed $(DATASET_SEED) --variants $(DATASET_VARIANTS)
	$(PYTHON) tools/generateCharsMultiFont.py --seed $(DATASET_SEED) --variants $(DATASET_VARIANTS) --digits-only

# Lines of text for the line reader, and its training (about an hour on 16 cores)
LINES ?= 480000
lines:
	@ls $(IODIR)/fonts/*.ttf >/dev/null 2>&1 || echo "Tip: run 'make fonts' first; with system fonts only, unseen fonts are read much worse."
	$(PYTHON) tools/generateLines.py --train $(LINES)

# English and Portuguese words that settle doubtful readings; used if it is beside the line reader
words:
	$(PYTHON) tools/makeWords.py --output $(IODIR)/models/words.txt

# How likely letters are after others; used if it is beside the line reader. Downloads 120 MB of text
language:
	$(PYTHON) tools/makeLanguage.py --output $(IODIR)/models/language.bin

# The README's images, from the text in diagrams.md (needs Playwright)
diagrams:
	$(PYTHON) tools/drawDiagrams.py

# Reference of the C code, from its comments (needs Doxygen), in docs/html
docs:
	doxygen Doxyfile

train-lines: $(TARGET)
	./$(TARGET) train --lines $(IODIR)/lines

dataset-archive:
	mkdir -p dist
	tar -czf dist/$(DATASET_ARCHIVE) $(DATASET_DIRS)
	cd dist && sha256sum $(DATASET_ARCHIVE) > $(DATASET_ARCHIVE).sha256

dataset-download:
	mkdir -p dist
	curl -fL -o dist/$(DATASET_ARCHIVE) $(DATASET_URL)/$(DATASET_ARCHIVE)
	curl -fL -o dist/$(DATASET_ARCHIVE).sha256 $(DATASET_URL)/$(DATASET_ARCHIVE).sha256
	cd dist && sha256sum -c $(DATASET_ARCHIVE).sha256
	tar -xzf dist/$(DATASET_ARCHIVE)

# Clean
clean:
	rm -rf $(OBJDIR)
	rm -f $(TARGET) $(TARGET_TESTS) $(TARGET_TESTS).d

# Clean models only
clean-models:
	rm -f $(IODIR)/models/*.bin

# Clean configs only
clean-configs:
	rm -f $(IODIR)/configs/best_config*.txt

# Full clean (everything)
clean-all: clean clean-models clean-configs

# Full rebuild
rebuild: clean all

# Show structure
structure:
	@echo "Source structure:"
	@echo "  miniAI.c"
	@echo "  src/"
	@echo "    cli/          - CLI parsing and command dispatch"
	@echo "      commands/   - Command implementations"
	@echo "    core/         - Core neural network (Arena, Tensor, Model, etc)"
	@echo "    dataset/      - Dataset management and test utilities"
	@echo "    image/        - Image loading and preprocessing"
	@echo "    utils/        - General utilities"
	@echo "    tests/        - Unit tests"
	@echo "  IO/"
	@echo "    MemoryDatasets.c - Static in-memory datasets"
	@echo "    images/       - PNG datasets"
	@echo "    models/       - Trained models"
	@echo "    configs/      - Best hyperparameter configs (by benchmark)"

# Count lines of code
loc:
	@echo "Lines of code:"
	@wc -l miniAI.c $(SRCDIR)/*/*.c $(SRCDIR)/*/*/*.c $(IODIR)/*.c 2>/dev/null | tail -1

# Help
help:
	@echo "miniAI Makefile - Organized Structure"
	@echo ""
	@echo "Build targets:"
	@echo "  all              - Build miniAI executable"
	@echo "  clean            - Remove build files"
	@echo "  clean-models     - Remove trained models"
	@echo "  clean-configs    - Remove hyperparameter configs"
	@echo "  clean-all        - Remove everything (build + models + configs)"
	@echo "  rebuild          - Clean and rebuild"
	@echo ""
	@echo ""
	@echo "Dataset (PNG images are not in git):"
	@echo "  make dataset              		- Generate PNG datasets from installed fonts"
	@echo "  make dataset-download     		- Download the released PNG datasets"
	@echo ""
	@echo "Run shortcuts:"

	@echo "  make unit-tests          		- Build and run unit tests"
	@echo ""
	@echo "  make run         				- Show help"
	@echo ""
	@echo "  make train-static       		- Train alpha (static)"
	@echo "  make train-static-digits		- Train digits (static)"
	@echo "  make train-png   				- Train alpha (PNG)"
	@echo "  make train-png-digits  		- Train digits (PNG)"
	@echo "  make train-resume-static   		- Resume alpha training (static)"
	@echo "  make train-resume-static-digits	- Resume digits training (static)"
	@echo "  make train-resume-png	   			- Resume alpha training (png)"
	@echo "  make train-resume-png-digits		- Resume digits training (png)"
	@echo ""
	@echo "  make test-static 					- Test alpha model (static)"
	@echo "  make test-static-digits			- Test digits model (static)"
	@echo "  make test-png    					- Test alpha model (PNG)"
	@echo "  make test-png-digits    			- Test digits model (PNG)"
	@echo "  make test-image IMG=test.png      	- Test image with PNG alpha model"
	@echo "  make test-image-digits IMG=img.png - test image with PNG digits model"
	@echo ""
	@echo "  make benchmark-static   		- Benchmark alpha dataset (static)"
	@echo "  make benchmark-static-digits 	- Benchmark digits dataset (static)"
	@echo "  make benchmark-png				- Benchmark alpha dataset (PNG)"
	@echo "  make benchmark-png-digits		- Benchmark digits dataset (PNG)"
	@echo ""
	@echo ""
	@echo "Info targets:"
	@echo "  make structure   - Show directory structure"
	@echo "  make docs        - Build the code reference in docs/html (needs Doxygen)"
	@echo "  make loc         - Count lines of code"
	@echo "  make help        - Show help"
	@echo ""
	@echo ""
	@echo "Direct usage:"
	@echo "  ./miniAI train --dataset digits --static"
	@echo "  ./miniAI train --dataset digits --data"
	@echo "  ./miniAI test --model IO/models/digit_brain_png.bin --image test.png"
	@echo "  ./miniAI benchmark --dataset digits --data --reps 5"
	@echo "  ./miniAI recognize --model IO/models/alpha_brain_png.bin --image phrase.png"
	@echo ""

.PHONY: FORCE fonts lines words language diagrams docs train-lines all clean clean-models clean-configs clean-all rebuild run unit-tests version \
	train train-static-digits train-static train-png train-png-digits \
	train-resume-static train-resume-static-digits train-resume-png train-resume-png-digits \
	test test-static test-static-digits test-png test-png-digits test-image test-image-digits \
	eval benchmark benchmark-static benchmark-static-digits benchmark-png benchmark-png-digits \
	recognize recognize-phrase \
	dataset dataset-archive dataset-download \
	structure loc help

-include $(OBJ_ALL:.o=.d)

# The reader for the browser (needs Emscripten): WebAssembly inside one script, used by the demo page
WEB_OUT = .github/workflows/website/demo/miniai.js
WEB_SRCS = $(SRCDIR)/web/WebApi.c $(SRC_CORE) $(SRC_CORE_MODELS) $(SRC_IMAGE) $(SRC_UTILS) $(SRCDIR)/dataset/Metrics.c

web:
	emcc -O3 -msimd128 -ffast-math -fno-finite-math-only -I./IO/external $(WEB_SRCS) -o $(WEB_OUT) \
		-sMODULARIZE -sEXPORT_NAME=createMiniAI -sSINGLE_FILE -sENVIRONMENT=web,worker,node \
		-sALLOW_MEMORY_GROWTH -sMAXIMUM_MEMORY=2GB -sSTACK_SIZE=1MB \
		-sEXPORTED_FUNCTIONS=_webOpenModel,_webLoadWords,_webLoadLanguage,_webRead,_webSavePdf,_webNameLetter,_malloc,_free \
		-sEXPORTED_RUNTIME_METHODS=FS,ccall,UTF8ToString,HEAPU8
	@echo "Browser version in $(WEB_OUT)"

# What the demo page draws PDF pages with: pdf.js by Mozilla, Apache 2.0. The version is fixed and checked.
PDFJS = pdfjs-dist-6.5.438.tgz
PDFJS_SHA256 = 7461aefcd27c4ef0dd76f9ca5760f09466eb6b3f934432670c12132e7b3d6faa
PDFJS_OUT = .github/workflows/website/demo/pdf
web-pdf:
	mkdir -p dist/pdfjs $(PDFJS_OUT)/wasm
	curl -sSfL --retry 3 https://registry.npmjs.org/pdfjs-dist/-/$(PDFJS) -o dist/$(PDFJS)
	echo "$(PDFJS_SHA256)  dist/$(PDFJS)" | shasum -a 256 -c -
	tar -xzf dist/$(PDFJS) -C dist/pdfjs
	cp dist/pdfjs/package/legacy/build/pdf.min.mjs dist/pdfjs/package/legacy/build/pdf.worker.min.mjs dist/pdfjs/package/LICENSE $(PDFJS_OUT)
	cp $(addprefix dist/pdfjs/package/wasm/,jbig2.wasm openjpeg.wasm qcms_bg.wasm LICENSE_*) $(PDFJS_OUT)/wasm
	cp -R dist/pdfjs/package/standard_fonts $(PDFJS_OUT)

.PHONY: web web-pdf
