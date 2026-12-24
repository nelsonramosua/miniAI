/**
 * @file
 * @brief Finds the images behind files, folders and PDF documents.
 */
#define _GNU_SOURCE
#include "../../headers/cli/Inputs.h"
#include <dirent.h>
#include <errno.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/** Whether a name ends in one of the endings, in small or capital letters. The list ends with NULL. */
static int endsIn(const char *name, const char *const *endings) {
    const char *dot = strrchr(name, '.');
    for (int i = 0; dot && endings[i]; i++) if (strcasecmp(dot, endings[i]) == 0) return 1;
    return 0;
}

static int isPdf(const char *name) { return endsIn(name, (const char *const[]){ ".pdf", NULL }); }

/** For scandir(): images and PDF documents that are not hidden. */
static int isReadable(const struct dirent *entry) {
    return entry->d_name[0] != '.' &&
           (isPdf(entry->d_name) || endsIn(entry->d_name, (const char *const[]){ ".png", ".jpg", ".jpeg", ".bmp", ".gif", NULL }));
}

static int isFolder(const char *path) {
    struct stat s;
    return stat(path, &s) == 0 && S_ISDIR(s.st_mode);
}

/** `folder/name`, malloc'd, or NULL if out of memory. */
static char* inFolder(const char *folder, const char *name) {
    size_t size = strlen(folder) + strlen(name) + 2;
    char *path = malloc(size);
    if (path) snprintf(path, size, "%s/%s", folder, name);
    return path;
}

int inputsAreMany(char *const *paths, int count) {
    return count > 1 || (count == 1 && (isPdf(paths[0]) || isFolder(paths[0])));
}

/** Draws every page of a document into a folder. @return 0, or -1 with a message. */
static int drawPages(const char *pdf, const char *folder) {
    char *prefix = inFolder(folder, "page"), *path = inFolder(".", pdf);
    if (!prefix || !path) { free(prefix); free(path); fprintf(stderr, "Error: Out of memory\n"); return -1; }
    // A name that starts with a dash would be taken for an option
    char *command[] = { "pdftoppm", "-r", "200", "-png", pdf[0] == '-' ? path : (char*)pdf, prefix, NULL };
    pid_t child;
    int status = 0, failed = posix_spawnp(&child, command[0], NULL, NULL, command, environ);
    if (!failed) while (waitpid(child, &status, 0) < 0 && errno == EINTR) { }
    free(prefix);
    free(path);
    if (failed || (WIFEXITED(status) && WEXITSTATUS(status) == 127)) {
        fprintf(stderr, "Error: PDF documents need pdftoppm; install Poppler (poppler-utils)\n");
        return -1;
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) { fprintf(stderr, "Error: Could not open %s\n", pdf); return -1; }
    return 0;
}

/** Reads the pages of a document. @return How many failed; 1 if it could not be opened. */
static int readPdf(const char *pdf, InputReader read, void *context) {
    const char *base = getenv("TMPDIR");
    char *folder = inFolder(base && *base ? base : "/tmp", "miniAI-XXXXXX");
    if (!folder || !mkdtemp(folder)) {
        fprintf(stderr, "Error: Could not make a temporary folder\n");
        free(folder);
        return 1;
    }
    struct dirent **pages = NULL;
    int failed = drawPages(pdf, folder) != 0;
    int count = scandir(folder, &pages, isReadable, alphasort);   // numbers are padded with zeros
    if (!failed && count < 1) { fprintf(stderr, "Error: No pages in %s\n", pdf); failed = 1; }
    for (int i = 0; i < count; i++) {
        char *file = inFolder(folder, pages[i]->d_name);
        if (!file) failed++;
        else {
            if (read(&(Input){ .file = file, .source = pdf, .page = i + 1 }, context) != 0) failed++;
            unlink(file);
        }
        free(file);
        free(pages[i]);
    }
    free(pages);
    rmdir(folder);
    free(folder);
    return failed;
}

static int readFile(const char *path, InputReader read, void *context) {
    if (isPdf(path)) return readPdf(path, read, context);
    return read(&(Input){ .file = path, .source = path }, context) != 0;
}

int inputsRead(char *const *paths, int count, InputReader read, void *context) {
    int failed = 0;
    for (int i = 0; i < count; i++) {
        if (!isFolder(paths[i])) { failed += readFile(paths[i], read, context); continue; }
        struct dirent **entries = NULL;
        int found = scandir(paths[i], &entries, isReadable, alphasort);
        if (found < 1) { fprintf(stderr, "Error: No images in %s\n", paths[i]); failed++; }
        for (int k = 0; k < found; k++) {
            char *path = inFolder(paths[i], entries[k]->d_name);
            if (path) failed += isFolder(path) ? 0 : readFile(path, read, context);
            else failed++;
            free(path);
            free(entries[k]);
        }
        free(entries);
    }
    return failed;
}
