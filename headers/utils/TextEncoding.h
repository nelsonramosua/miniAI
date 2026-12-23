#ifndef TEXTENCODING_H
#define TEXTENCODING_H

// The line reader has one class per character, so inside it a character is one byte: Windows-1252,
// which is Latin-1 plus a few signs such as the dash and the bullet. Files and terminals use UTF-8.

#define TEXT_UNKNOWN '\x1A'   // stands for characters outside Windows-1252

// UTF-8 to one byte per character. Marks that look alike in small print become one: curly quotes
// are straight, the short dash is a hyphen, a middle dot is a bullet and an ellipsis is three dots.
// Returns malloc'd text.
char* textFromUtf8(const char *utf8);

// One byte per character to UTF-8. Returns malloc'd text.
char* textToUtf8(const char *text);

// The same as a JSON string, with its quotes. Returns malloc'd text.
char* textToJson(const char *text);

#endif // TEXTENCODING_H
