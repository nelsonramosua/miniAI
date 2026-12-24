/**
 * @file
 * @brief One byte per character inside, UTF-8 outside.
 *
 * The line reader has one class per character, so inside it a character is one byte: Windows-1252, which is
 * Latin-1 plus a few signs such as the dash and the bullet. Files and terminals use UTF-8.
 */
#ifndef TEXTENCODING_H
#define TEXTENCODING_H

#define TEXT_UNKNOWN '\x1A'   ///< Stands for characters outside Windows-1252

/**
 * UTF-8 to one byte per character. Marks that look alike in small print become one: curly quotes are
 * straight, the short dash is a hyphen, a middle dot is a bullet and an ellipsis is three dots.
 * @return malloc'd text, or NULL if out of memory.
 */
char* textFromUtf8(const char *utf8);

/**
 * One byte per character to UTF-8.
 * @return malloc'd text, or NULL if out of memory.
 */
char* textToUtf8(const char *text);

/**
 * One byte per character to a JSON string in UTF-8, with its quotes.
 * @return malloc'd text, or NULL if out of memory.
 */
char* textToJson(const char *text);

#endif // TEXTENCODING_H
