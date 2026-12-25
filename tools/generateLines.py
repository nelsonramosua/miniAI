#!/usr/bin/env python3
"""Draw labelled lines of text the way web pages show them, to train the line reader.

Writes IO/lines/train.lines and val.lines (format: headers/dataset/LineDataset.h). Lines are English
and Portuguese words, numbers, punctuation, lines of code (many from Python's own library) and
formulas, in many fonts, weights, sizes and colours. Icons and bits of pictures stand beside some
lines, or alone with an empty label, to teach that they are not text. Fonts held out for validation only appear in val.lines; those held out for testing appear in
neither. Portuguese words come from the dictionary of LibreOffice, downloaded once to IO/fonts.

    python3 tools/downloadFonts.py
    python3 tools/generateLines.py --train 480000
    ./miniAI train --lines IO/lines
"""
import argparse
import glob
import hashlib
import io
import math
import multiprocessing
import os
import random
import re
import shutil
import statistics
import struct
import urllib.request

from fontTools.ttLib import TTFont
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

import generateCharsMultiFont as chars

# As in src/dataset/Dataset.c
VAL_SYSTEM = ("comic", "cour", "freemono", "noto")
TEST_SYSTEM = ("georgia", "trebuc", "ubuntu", "roboto")
DICTIONARY = "/usr/share/dict/words"
COMMON = """the of and to a in is you that it he was for on are as with his they I at be this have from or one had by
word but not what all were we when your can said there use an each which she do how their if will up other about out
many then them these so some her would make like him into time has look two more write go see number no way could people
my than first water been call who oil its now find long down day did get come made may part over new sound take only
little work know place year live me back give most very after thing our just name good sentence man think say great where
help through much before line right too mean old any same tell boy follow came want show also around form three small set
put end does another well large must big even such because turn here why ask went men read need land different home us
move try kind hand picture again change off play spell air away animal house point page letter mother answer found study
still learn should world high every near add food between own below country plant last school father keep tree never start
city earth eye light thought head under story saw left few while along might close something seem next hard open example
begin life always those both paper together got group often run important until children side feet car mile night walk
white sea began grow took river four carry state once book hear stop without second later miss idea enough eat face watch
far really almost let above girl sometimes mountain cut young talk soon list song being leave family it search free
online site web email link code data software security support privacy cookies settings account sign log download upload
menu contact service services product products price shop cart order shipping news article blog post comment comments
share video photo image gallery music game games mobile app apps website browser server network internet computer
technology science health business education government community history culture travel sports weather policy terms
conditions rights reserved copyright powered version update release latest documentation guide tutorial reference examples
developer developers design project projects source open tools features overview introduction getting started resources
events team careers jobs press media partners customers company global international national university research
learning teaching student program public private local today tomorrow yesterday Monday Tuesday Wednesday Thursday Friday
Saturday Sunday January February March April June July August September October November December English language
password username profile settings help center feedback report issue request submit cancel continue accept reject close
save edit delete create view details information available popular related recommended categories tags archive previous
subscribe newsletter follow join member membership donate welcome thank please click button window file files folder
""".split()

COMMON_PT = """o a os as um uma uns umas de do da dos das em no na nos nas por pelo pela para com sem sob sobre
entre até desde e ou mas nem que se como quando onde porque porquê também já não sim só mais menos muito muita muitos
muitas pouco tão assim aqui aí ali lá hoje ontem amanhã agora depois antes sempre nunca ainda ser é és são era foi está
estão estava ter tem têm tinha há haver fazer faz pode podem poder deve devem dizer diz disse ir vai vão ver vê dar dá
eu tu ele ela nós vós eles elas me te lhe lhes meu minha teu tua seu sua nosso nossa este esta esse essa isto isso
aquilo aquele aquela àquele à às ao aos quem qual quais cada todo toda todos todas outro outra mesmo mesma ano anos dia
dias mês meses semana hora horas minuto vez vezes tempo vida mundo país países cidade casa rua água mão mãe pai irmão
irmã avó avô filho criança crianças homem mulher pessoa pessoas nome número página páginas início fim ajuda contacto
contactos sessão iniciar sair entrar registo registar conta palavra-passe utilizador pesquisa pesquisar procurar notícias
notícia última últimas atualização atualizações informação informações serviço serviços educação saúde ciência história
política políticas economia opinião cultura música música vídeo vídeos imagem imagens área áreas região regiões câmara
município freguesia governo república Portugal português portuguesa portugueses língua Lisboa Porto Aveiro Coimbra Évora
Setúbal Açores Madeira Brasil Europa São João José António Inês Conceição Gonçalves Guimarães escola universidade
instituto ministério direção secretário reunião decisão questão questões razão solução situação condição condições
relação produção organização administração comunicação formação informática eletrónica telecomunicações matemática física
química biologia técnico técnica público pública privado única único último próximo próxima primeiro segundo terceiro
março fevereiro janeiro abril maio junho julho agosto setembro outubro novembro dezembro segunda-feira terça-feira
quarta-feira quinta-feira sexta-feira sábado domingo às preço preços euro euros grátis compra comprar envio encomenda
código ficheiro ficheiros transferir descarregar definições opções cópia guardar eliminar alterar adicionar avançado
privacidade termos cookies aceitar rejeitar direitos reservados telefone telemóvel endereço morada código-postal horário
aberto fechado atenção obrigado obrigada olá bem-vindo faça saiba leia veja você vocês três dez cem mil milhões
pinguim linguística cinquenta tranquilo pão pães cães limões maçã coração avião põe compõe opõe ímpar útil fácil difícil
possível impossível responsável disponível além através então porém contudo nível níveis papéis hotéis juízo saída""".split()

PUNCTUATION = "!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
ACCENTED = "ÀÁÂÃÇÉÊÍÓÔÕÚÜàáâãçéêíóôõúü"
# As CHARMAP_LINES in headers/core/models/LineReader.h
CHARACTERS = ("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789 " + PUNCTUATION +
              "—•©®°ªº«»€£×" + ACCENTED)
ACCENTS = {"a": "áàâã", "e": "éê", "i": "í", "o": "óôõ", "u": "úü", "c": "ç"}
VARIANTS = "“”‘’–…·"   # drawn at times, but labelled as the plain mark they look like
CODE_SHARE = 0.2       # of the lines
FORMULA_SHARE = 0.05
ICON_BESIDE_SHARE = 0.08
ICON_ALONE_SHARE = 0.035
CLUTTER_SHARE = 0.015
FRAME_SHARE = 0.07        # of the shorter lines, in a frame as on buttons and badges
NEIGHBOUR_SHARE = 0.06    # with a slice of the line above or below
STRUCK_SHARE = 0.02       # as old prices
PICTURE_SHARE = 0.06      # over a picture
WORN_SHARE = 0.1          # of the photographed ones, as printed by a worn thermal printer
SHAKEN_SHARE = 0.3        # of the photographed ones, taken with a moving hand
GRID_SHARE = 0.25         # of short photographed ones, in the cell of a table
RARE_SHARE = 0.025        # of the words, chosen for a character that is seldom seen otherwise
RARE = "ÜÔÂüôÕÀÊâ~£à"
# Icons that show letters or look like a character
NOT_ICONS = re.compile(r"""\d|(^|[-_ ])(uni.*|letter|text|textsms|abc|alpha|font|hd|hdr|sd|gif|cc|tv|ad|ads|sign|plus|minus|add|remove|
    equals?|hashtag|percent|percentage|at|asterisk|quote|slash|code|copyright|registered|trademark|title|question|exclamation|
    info|help|bold|italic|underlined?|type|spellcheck|mark|xmark|times|close|clear|cancel|x|dash|dot|dots|ellipsis|more|
    period|colon|horizontal|vertical|rule|bar|pipe|tilde|parking|hospital|euro|money|atm|fiber|greater|less|than|
    (chevron|angle|angles|caret|navigate|arrow|keyboard|double)[-_](arrow[-_])?(left|right|next|before|back|forward).*|
    translate|language|badge|alphabet|omega|pi|sigma|infinity|lambda|circle|square|stop|one|two|three|four|five|six|
    seven|eight|nine|zero|new|http|https|lte|mobiledata|vpn|wifi_calling|hdr_.*|raw_.*|deadend|dead_end|
    .*symbol|currency.*|numbers|drag_handle|(more|dots)[-_].*|priority_high|low_priority|terminal|quote.*|heading.*|.*format.*|
    text_.*|closed_caption.*|.*closed.*caption.*|.*help.*|rtt|equal|.*size.*|.*case.*|.*language.*|.*numeric.*|sterling.*|yen.*|won.*|
    .*sign|hashtag.*|at_.*|.*parking.*|.*exclamation.*|.*question.*)$|filetype|mobiledata""", re.VERBOSE)
BRANDS = set("""github twitter instagram youtube whatsapp apple android windows discord reddit reddit-alien telegram spotify
tiktok linux docker gitlab git-alt python chrome firefox-browser edge slack dribbble mastodon bluesky twitch
facebook-messenger steam trello snapchat soundcloud figma bluetooth rust""".split())
PORTUGUESE = os.path.join(chars.FONT_DIR, "pt_PT.dic")
PORTUGUESE_URL = ("https://raw.githubusercontent.com/LibreOffice/dictionaries/"
                  "fe49c662796b47cb19732d18114610a58848f5cb/pt_PT/pt_PT.dic")
PORTUGUESE_SHA = "e29ba2d7aa8a2ad43e9cb46ac6473064b661545c87002aea90e18899d98d3cc9"

CODE_LINES = []
DICTIONARY_WORDS = []
DICTIONARY_WORDS_PT = []
WITH_RARE = {}   # words of the dictionary by the rare characters in them
FONTS = {}
ICONS = {}
NORMAL = statistics.NormalDist()
BELL = [NORMAL.inv_cdf((v + 0.5) / 256) for v in range(256)]


def grain(size, sigma, rng):
    """Noise around a middle gray. PIL's own effect_noise is different on every run."""
    noise = Image.frombytes("L", size, rng.randbytes(size[0] * size[1]))
    return noise.point([min(255, max(0, round(128 + sigma * b))) for b in BELL])


def load_words():
    with open(DICTIONARY) as f:
        return [w for w in f.read().split() if w.isascii() and w.isalpha() and len(w) <= 14]


def load_portuguese():
    if not os.path.exists(PORTUGUESE):
        request = urllib.request.Request(PORTUGUESE_URL, headers={"User-Agent": "python-urllib"})
        with urllib.request.urlopen(request, timeout=60) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != PORTUGUESE_SHA:
            raise SystemExit(f"Error: {PORTUGUESE_URL} is not the expected file")
        os.makedirs(chars.FONT_DIR, exist_ok=True)
        with open(PORTUGUESE, "wb") as f:
            f.write(data)
    with open(PORTUGUESE, encoding="utf-8") as f:
        words = {line.split("\t")[0].split("/")[0].strip() for line in f}
    return sorted(w for w in words if 1 < len(w) <= 16 and w.replace("-", "").isalpha() and set(w) <= set(CHARACTERS))


def load_code():
    """Lines of the modules that come with Python."""
    lines = set()
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.__file__), "*.py"))):
        with open(path, encoding="utf-8", errors="replace") as f:
            lines.update(" ".join(line.split()) for line in f)   # nobody can count the spaces in a picture
    return sorted(line for line in lines if 2 < len(line) <= 90 and set(line) <= set(CHARACTERS))


def drawable(path):
    """The characters a font really has: others would show as empty boxes."""
    with TTFont(path, fontNumber=0, lazy=True) as f:
        mapped = f.getBestCmap() or {}
    font = chars.load_font(path, 40)

    def shape(c):
        return font.getmask(c, "L").size, bytes(font.getmask(c, "L"))
    # Some draw the plain letter in place of one that they lack
    plain = {c: base for base, marked in ACCENTS.items() for c in marked} | {"ª": "a", "º": "o"}
    plain |= {c.upper(): base.upper() for c, base in plain.items() if c in ACCENTED}
    return frozenset(c for c in CHARACTERS + VARIANTS if c == " " or (
        ord(c) in mapped and font.getmask(c, "L").getbbox() and not (c in plain and shape(c) == shape(plain[c]))))


def draws_lower_case(path):
    """False for fonts that show small letters as capitals, whose labels would be wrong."""
    font = chars.load_font(path, 60, 600)   # thin strokes all look alike when reduced
    same = 0
    for pair in ("aA", "eE", "gG", "rR", "nN"):
        shapes = []
        for c in pair:
            mask = font.getmask(c, "L")
            if not mask.size[0] or not mask.size[1]:
                return False
            shapes.append(Image.frombytes("L", mask.size, bytes(mask)).resize((16, 16), Image.BOX).tobytes())
        same += sum(abs(a - b) for a, b in zip(*shapes)) / 256 < 28
    return same < 3


def find_fonts():
    fonts = {"train": [], "val": []}
    seen = set()
    for path in chars.FONT_CANDIDATES + sorted(glob.glob(os.path.join(chars.FONT_DIR, "*.ttf"))):
        try:
            face = ImageFont.truetype(path, 12).getname()
        except OSError:
            continue
        if face in seen:
            continue
        seen.add(face)
        name = os.path.basename(path).lower()
        split = ("val" if name.startswith("val-") or name.startswith(VAL_SYSTEM) else
                 "test" if name.startswith("test-") or name.startswith(TEST_SYSTEM) else "train")
        if split != "test":
            fonts[split].append((path, draws_lower_case(path), drawable(path)))
    return fonts


def find_icons():
    """Pairs (font file, character) for each split."""
    icons, names = {"train": [], "val": []}, {}
    for path in sorted(glob.glob(os.path.join(chars.FONT_DIR, "icons", "*")), reverse=True):   # the outlined ones have names
        with TTFont(path, lazy=True) as f:
            mapped = f.getBestCmap()
        for code, name in mapped.items():
            if name.startswith("uni"):
                name = names.get(code, name)
            elif "Material" in path:
                names[code] = name
            if code > 0xFF and (name in BRANDS if "brands" in path else not NOT_ICONS.search(name)):
                icons[os.path.basename(path).split("-")[0]].append((path, chr(code)))
    return icons


def rare_word(rng):
    """A word with a character that is seldom seen, or that character in a price or a path."""
    c = rng.choice(RARE)
    if c == "£":
        return f"£{rng.randint(1, 999)}" + rng.choice(("", f".{rng.randint(0, 99):02d}"))
    if c == "~":
        return rng.choice(("~/", "~", "~")) + rng.choice((rng.choice(COMMON).lower(), str(rng.randint(1, 500))))
    words = WITH_RARE.get(c.lower())
    word = rng.choice(words) if words else rng.choice([w for w in rng.sample(DICTIONARY_WORDS, 60) if "u" in w] or ["bilingue"]).replace("u", "ü", 1)
    return word.upper() if c.isupper() else word


def random_word(rng, portuguese=False):
    if rng.random() < RARE_SHARE:
        return rare_word(rng)
    kind = rng.random()
    if kind < 0.50:
        return rng.choice(COMMON_PT if portuguese else COMMON)
    if kind < 0.86:
        return rng.choice(DICTIONARY_WORDS_PT if portuguese else DICTIONARY_WORDS)
    if kind < 0.94:
        return str(rng.choice((rng.randint(0, 99), rng.randint(1900, 2030), rng.randint(0, 99999))))
    letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
    if portuguese and kind < 0.97:   # rare accents in every place
        word = rng.choice(DICTIONARY_WORDS)
        return "".join(rng.choice(ACCENTS[c]) if c in ACCENTS and rng.random() < 0.4 else c for c in word)
    if kind < 0.97:   # names of things: getElement, HTTP2, x86
        word = rng.choice(COMMON) + rng.choice(COMMON).capitalize()
        return word if rng.random() < 0.6 else "".join(rng.choices(letters[:26] + letters[52:], k=rng.randint(2, 6)))
    return "".join(rng.choices(letters, k=rng.randint(1, 10)))


def random_token(rng, portuguese):
    """Things that are not words: prices, dates, addresses, code."""
    n, word = rng.randint, lambda: rng.choice(COMMON).lower()
    return rng.choice((
        lambda: f"{rng.choice('$€£')}{n(1, 999)}.{n(0, 99):02d}",
        lambda: f"{n(1, 999)},{n(0, 99):02d} €" if portuguese else f"${n(1, 99)}",
        lambda: f"{n(1, 999)}{rng.choice(',. ')}{n(0, 999):03d}",
        lambda: f"{n(0, 100)}%" if rng.random() < 0.6 else f"{n(0, 99)}.{n(0, 9)}%",
        lambda: f"{n(1, 31):02d}{rng.choice('/-.')}{n(1, 12):02d}{rng.choice('/-.')}{n(1950, 2030)}",
        lambda: f"{n(1950, 2030)}-{n(1, 12):02d}-{n(1, 31):02d}",
        lambda: f"{n(0, 23)}:{n(0, 59):02d}" + rng.choice(("", "", " AM", " PM", f":{n(0, 59):02d}")),
        lambda: f"{n(0, 23)}h{n(0, 59):02d}",
        lambda: rng.choice(("v", "")) + f"{n(0, 20)}.{n(0, 30)}" + rng.choice(("", f".{n(0, 30)}")),
        lambda: rng.choice(("www.", "https://", "http://", "")) + f"{word()}{rng.choice(('.com', '.org', '.pt', '.net', '.io'))}"
                + rng.choice(("", "/", f"/{word()}", f"/{word()}/{word()}?{word()}={n(0, 99)}")),
        lambda: f"{word()}{rng.choice(('', '.', '_'))}{word()}@{word()}.{rng.choice(('com', 'pt', 'org'))}",
        lambda: rng.choice("@#") + word() + rng.choice(("", str(n(1, 99)))),
        lambda: f"{word()}_{word()}" + rng.choice(("", "()", f"({word()})", f"[{n(0, 9)}]", ";")),
        lambda: f"{word()}.{word()}({rng.choice(('', word(), chr(34) + word() + chr(34)))})" + rng.choice(("", ";")),
        lambda: f"{word()} {rng.choice(('=', '==', '+', '+=', '<', '>', '!=', '->', '=>', '&&', '||', '<=', '*', '/', '-'))} {rng.choice((word(), str(n(0, 99))))}",
        lambda: "{" + rng.choice((word(), f" {word()}: {n(0, 99)} ")) + "}",
        lambda: f"<{rng.choice(('', '/'))}{word()}>",
        lambda: rng.choice(("--", "-", "~/", "/", "./", "$", "\\", "`", "*", "^")) + word(),
        lambda: f"`{word()}`" if rng.random() < 0.5 else f"C:\\{word()}\\{word()}",
        lambda: f"{word()}.{rng.choice(('txt', 'pdf', 'c', 'py', 'js', 'html', 'png', 'zip'))}",
        lambda: f"{n(1, 99)}.{rng.choice('ºª')}" if rng.random() < 0.5 else f"{n(1, 99)}{rng.choice('ºª')}",
        lambda: f"{n(-9, 45)}{rng.choice(('°', ' °', '°'))}{rng.choice('CF')}",
        lambda: f"{n(2, 4096)}{rng.choice(('×', ' × ', 'x'))}{n(2, 4096)}",
        lambda: f"{rng.choice('©®')} {n(1990, 2030)}" if rng.random() < 0.6 else f"{word().capitalize()}{rng.choice('®©')}",
        lambda: f"[{n(1, 99)}]" if rng.random() < 0.5 else f"({n(1, 9999)})",
        lambda: f"+{n(1, 399)} {n(100, 999)} {n(100, 999)} {n(100, 999)}",
        lambda: f"{rng.choice('ABCDEFGHJKLM')}. {rng.choice(COMMON).capitalize()}",
        lambda: "".join(rng.choices(PUNCTUATION, k=n(1, 4))),
    ))()


def punctuate(words, rng, portuguese):
    """Puts marks after, around and between words."""
    out = []
    for word in words:
        kind = rng.random()
        if kind < 0.24:
            word = random_token(rng, portuguese)
        elif kind < 0.32:
            left, right = rng.choice(("()", "()", "()", '""', '""', "''", "[]", "«»" if portuguese else '""'))
            word = left + word + right
        elif kind < 0.38:
            word += rng.choice(("-", "-", "/", "'s" if not portuguese else "-se", "'")) + (
                random_word(rng, portuguese) if rng.random() < 0.7 else "")
        elif kind < 0.41 and not portuguese:
            word = rng.choice("don't can't it's I'm you're we'll didn't that's isn't what's I've they're let's won't".split())
        if rng.random() < 0.28:
            word += rng.choices((",", ".", ":", ";", "!", "?", "..."), (40, 28, 12, 5, 6, 7, 2))[0]
        out.append(word)
        if rng.random() < 0.07:
            out.append(rng.choice(("-", "-", "—", "|", "•", "&", "/", "+", ">", "=", "*")))
    if len(out) > 1 and out[-1] in ("-", "—", "|", "•"):
        out.pop()
    text = " ".join(out)
    if rng.random() < 0.12:
        text = rng.choice(("• ", "• ", "- ", "* ", f"{rng.randint(1, 20)}. ", f"{rng.randint(1, 9)}) ", "> ", "# ", "© ")) + text
    if len(words) > 2 and rng.random() < 0.25 and text[-1].isalnum():
        text += rng.choice("....:?!")
    return text


def short_text(rng):
    """What stands alone on maps, buttons, tables and badges."""
    n = rng.randint
    return rng.choice((
        lambda: str(n(0, 99)), lambda: str(n(0, 9)), lambda: str(n(100, 999)),
        lambda: f"{n(-9, 45)}°", lambda: f"{n(0, 100)}%", lambda: f"{n(1, 20)}.", lambda: f"({n(1, 99)})",
        lambda: rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), lambda: rng.choice("aeoàéAEOÀÉ"),
        lambda: rng.choice("OK Ok ok No On Off Go Up EN PT ES FR en pt Min Max min max All New Top Sim Não Ver Mar Sul CSS PDF RSS FAQ UTC".split()),
        lambda: rng.choice([w for w in rng.sample(COMMON + COMMON_PT, 40) if len(w) < 4] or ["in"]),
    ))()


def expression(rng, depth=0):
    """A value as most programming languages write it."""
    n = rng.randint
    name = lambda: rng.choice((rng.choice("abcfijklmnpqstuvwxyzABCNTXY"), rng.choice(COMMON).lower()))
    inner = lambda: expression(rng, depth + 1)
    if depth > 2 or rng.random() < 0.3:
        quote = rng.choice("\"\"'")
        return rng.choice((name, name, lambda: str(n(0, 20)), lambda: quote + name() + quote,
                           lambda: rng.choice(("True", "False", "None", "null", "true", "[]", "{}", "()", "0", "1", "-1"))))()
    comma = rng.choice((", ", ", ", ","))
    pad = " " if rng.random() < 0.15 else ""
    several = lambda: comma.join(inner() for _ in range(n(1, 3)))
    space = rng.choice((" ", " ", ""))
    return rng.choice((
        lambda: f"{name()}[{rng.choice((str(n(0, 9)), name(), f'{n(0, 3)}:', f':{n(1, 9)}', f'{name()}+1', '-1'))}]",
        lambda: f"{name()}({pad}{several()}{pad})",
        lambda: f"{name()}.{name()}({several() if rng.random() < 0.6 else ''})",
        lambda: f"[{pad}{several()}{pad}]",
        lambda: f"({pad}{inner()}{comma}{inner()}{pad})",
        lambda: "{" + pad + f"{inner()}: {inner()}" + pad + "}",
        lambda: inner() + space + rng.choice("+ - * / % == != < > <= >= && || & | << ^".split()) + space + inner(),
        lambda: f"[{pad}({several()}){comma}({several()}){pad}]",
    ))()


def code_text(rng):
    """One line of a program."""
    if rng.random() < 0.45:
        line = rng.choice(CODE_LINES)
        if len(line) > 50:   # long ones would be most of what is drawn
            line = line[:rng.randint(20, 60)].rstrip()
        return line
    n, value = rng.randint, lambda: expression(rng)
    name = lambda: rng.choice((rng.choice("abcfgijknpqstxyzN"), rng.choice(COMMON).lower(),
                               f"{rng.choice(COMMON)}_{rng.choice(COMMON)}".lower(),
                               rng.choice(COMMON).lower() + rng.choice(COMMON).capitalize()))
    return rng.choice((
        lambda: f"return {value()}", lambda: f"return {value()};", lambda: f"return [{value()}] + {name()}({name()}[1:],{name()}[1:])",
        lambda: "return" + rng.choice(("", ";")), lambda: f"def {name()}({name()}{rng.choice((',', ', '))}{name()}):",
        lambda: f"if {name()}{rng.choice(('==', ' == ', '!=', ' is '))}{value()}:", lambda: f"if ({value()}) {{",
        lambda: f"if {name()}==[] {rng.choice(('or', 'and'))} {name()}==[]:",
        lambda: f"for {name()} in {value()}:", lambda: f"for (int i = 0; i < {name()}; i++) {{",
        lambda: f"while {value()}:", lambda: rng.choice(("else:", "} else {", "}", "});", "];", "try:", "break;", "pass", "None", "True", "False", "[]", "{}", "();")),
        lambda: f"{name()} = {value()}", lambda: f"{name()} = {value()};", lambda: f"{name()} {rng.choice(('+=', '-=', '*=', '|='))} {value()}",
        lambda: f"{rng.choice(('int', 'char', 'float', 'const', 'let', 'var', 'static int', 'const char *', 'size_t', 'double'))} {name()} = {value()};",
        lambda: f"{rng.choice(('void', 'int', 'function', 'fn', 'func', 'float *'))} {name()}({rng.choice(('int', 'const char *', 'float', ''))} {name()}) {{",
        lambda: f">>> {value()}", lambda: f">>> {name()}({value()}, {value()})", lambda: f">>> {name()} = {value()}",
        lambda: f"$ {rng.choice(('git', 'cd', 'make', 'pip install', 'npm run', 'sudo apt', 'ls -la', 'cat', 'python3', 'docker'))} {name()}" + rng.choice(("", f" --{name()}", f" -{rng.choice('abcflmnopqrvx')}", f" | {name()}")),
        lambda: f"#include <{name()}.h>", lambda: f"#define {name().upper()} {n(0, 4096)}", lambda: f"import {name()}", lambda: f"from {name()} import {name()}",
        lambda: f"SELECT {rng.choice(('*', name()))} FROM {name()} WHERE {name()} = {n(0, 99)};",
        lambda: f"<{rng.choice(('div', 'a', 'p', 'span', 'li', 'img', 'input'))} {rng.choice(('class', 'id', 'href', 'src'))}=\"{name()}\">" + rng.choice(("", f"{name()}</{rng.choice(('a', 'p', 'li'))}>")),
        lambda: f"{name().replace('_', '-')}: {n(0, 64)}{rng.choice(('px', 'em', '%', 'rem', 's'))};", lambda: f".{name()} {{ {name()}: #{n(0, 0xFFFFFF):06x}; }}",
        lambda: f"\"{name()}\": {rng.choice((value(), str(n(0, 9999)), chr(34) + name() + chr(34)))},",
        lambda: f"{rng.choice(('//', '#', '/*', '--'))} {name()} {name()} {name()}", lambda: value(),
        lambda: f"print({value()})", lambda: f"console.log({value()});", lambda: f"printf(\"%{rng.choice('dsfxu')}\\n\", {name()});",
        lambda: f"{name()} => {value()}", lambda: f"lambda {name()}: {value()}", lambda: f"@{name()}", lambda: f"{name()}->{name()} = {value()};",
    ))()


def formula_text(rng):
    """A formula, and the places of its characters that stand low and small."""
    out, low = [], set()

    def put(text, lowered=False):
        if lowered:
            low.update(range(sum(map(len, out)), sum(map(len, out)) + len(text)))
        out.append(text)

    letters = rng.choice(("ABCPQRX", "abcxyzuvw", "xyz", "AC", "HCNOS", "pqr", "TVWS"))
    comma, space = rng.choice((", ", ", ", ",")), rng.choice((" ", " ", ""))

    def term():
        put(rng.choice(letters))
        if rng.random() < 0.8:
            put(rng.choice((str(rng.randint(0, 9)), str(rng.randint(0, 9)), "n", "i", "j", "k", "m", str(rng.randint(10, 40)), "i+1", "n-1")), True)

    kind = rng.random()
    if kind < 0.35:   # a list: A1, A2, ..., An
        left, right = rng.choice(("[]", "()", "{}", ("", ""), ("", "")))
        put(left)
        for i in range(rng.randint(1, 4)):
            if i:
                put(comma + ("..." + comma if rng.random() < 0.3 else ""))
            term()
        put(right)
    else:
        operators = rng.choice((("^",), ("+", "-"), ("*", "/", "+"), ("=", "+"), ("<", ">", "="), ("^", "=>")))
        for i in range(rng.randint(1, 4)):
            if i:
                put(space + rng.choice(operators) + space)
            if rng.random() < 0.2:
                put(str(rng.randint(2, 99)))
            term()
        if rng.random() < 0.5:
            put(space + rng.choice(("=", "=>", "<", ">")) + space)
            term()
    if rng.random() < 0.3:
        put(rng.choice((f" {rng.choice('eao')} ", " em que ", " where ", " and ", " são ", " is ")) + rng.choice(COMMON + COMMON_PT))
    return "".join(out), frozenset(low)


def random_text(rng):
    if rng.random() < 0.1:
        return short_text(rng)
    portuguese = rng.random() < 0.45
    words = [random_word(rng, portuguese) for _ in range(rng.choice((1, 1, 2, 2, 3, 3, 4, 5, 6)))]
    style = rng.random()
    if 0.18 <= style < 0.45:
        words = [w[0].upper() + w[1:] for w in words]
    text = punctuate(words, rng, portuguese) if rng.random() < 0.65 else " ".join(words)
    if style < 0.18:
        return text.upper()
    return text[0].upper() + text[1:] if style < 0.65 else text


def typeset(text, rng):
    """The same text with the marks a typographer would use."""
    text = text.replace("...", "…") if rng.random() < 0.5 else text
    if rng.random() < 0.5:
        out = []
        for i, c in enumerate(text):
            opens = i == 0 or text[i - 1] in " ([/-"
            out.append({'"': "“" if opens else "”", "'": "‘" if opens else "’"}.get(c, c))
        text = "".join(out)
    if rng.random() < 0.5:
        text = text.replace(" - ", " – ")
    return text.replace("•", "·") if rng.random() < 0.15 else text


def random_colours(rng):
    """Text and background with enough contrast to read."""
    def colour():
        if rng.random() < 0.5:
            v = rng.choice((0, 255, rng.randint(0, 60), rng.randint(200, 255)))
            return tuple(min(255, max(0, v + rng.randint(-8, 8))) for _ in range(3))
        return tuple(rng.randint(0, 255) for _ in range(3))

    def light(c):
        return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
    while True:
        ink, paper = colour(), colour()
        if abs(light(ink) - light(paper)) > rng.choice((50, 90, 130)):
            return ink, paper


def shaken(image, size, rng):
    """The line on a photograph taken with a moving hand. The hand moves unevenly, so letters look smeared or double."""
    length, angle = size * rng.uniform(0.08, 0.36), rng.uniform(0, math.pi)
    across, down, sag = math.cos(angle) * length, math.sin(angle) * length, rng.uniform(-0.25, 0.25)
    steps = max(3, math.ceil(length) + 1)
    ends = rng.uniform(0, 3)   # a hand is slowest where it turns: more light there
    paper, out, total = image.getpixel((0, 0)), None, 0.0
    room = math.ceil(length / 2)
    wide = Image.new("L", (image.width + 2 * room, image.height + 2 * room), paper)
    wide.paste(image, (room, room))
    image = wide
    for i in range(steps):
        at = 2 * i / (steps - 1) - 1
        dx, dy, weight = across * at / 2 - down * sag * at * at, down * at / 2 + across * sag * at * at, 1 + ends * at ** 4
        weight *= rng.uniform(0.6, 1.4)
        moved = image.transform(image.size, Image.AFFINE, (1, 0, dx, 0, 1, dy), Image.BILINEAR, fillcolor=paper)
        total += weight
        out = moved if out is None else Image.blend(out, moved, weight / total)
    return out


def photograph(image, size, rng):
    """The line as a phone camera would see it on paper: out of focus, moved, grainy and not quite level."""
    paper = image.getpixel((0, 0))
    low, high = image.getextrema()
    if rng.random() < 0.6:   # the sheet is neither flat nor straight
        room = max(1, round(size * 0.12))
        wide = Image.new("L", (image.width, image.height + 2 * room), paper)
        wide.paste(image, (0, room))
        tilt, bend = rng.uniform(-room, room), rng.uniform(-room, room) * 0.6
        steps = max(1, image.width // 24)
        edge = [i * image.width // steps for i in range(steps + 1)]
        drop = [tilt * (2 * x / image.width - 1) / 2 + bend * (2 * x / image.width - 1) ** 2 for x in edge]
        mesh = [((x0, 0, x1, wide.height), (x0, d0, x0, wide.height + d0, x1, wide.height + d1, x1, d1))
                for x0, x1, d0, d1 in zip(edge, edge[1:], drop, drop[1:]) if x1 > x0]
        image = wide.transform(wide.size, Image.MESH, mesh, Image.BICUBIC, fillcolor=paper)
    moved = rng.random()
    image = image.filter(ImageFilter.GaussianBlur(size * rng.uniform(0.015, 0.12 if rng.random() < 0.15 else 0.075)))
    if moved < SHAKEN_SHARE:
        image = shaken(image, size, rng)
    elif moved < SHAKEN_SHARE + 0.3:   # the hand moved a little
        weights = [0] * 25
        dx, dy = rng.choice(((1, 0), (0, 1), (1, 1), (1, -1)))
        for i in (-1, 0, 1) if size < 30 else (-2, -1, 0, 1, 2):
            weights[12 + i * dx + 5 * i * dy] = 1
        image = image.filter(ImageFilter.Kernel((5, 5), weights))
    fade = rng.uniform(0.35, 1)   # dim light: ink and paper come closer
    image = image.point([round(paper + (v - paper) * fade) for v in range(256)])
    noise = grain(image.size, (high - low) * fade * rng.uniform(0.01, 0.1), rng)
    image = ImageChops.add(image, noise, 1, -128)
    if rng.random() < 0.7:
        data = io.BytesIO()
        image.save(data, "JPEG", quality=rng.randint(35, 90))
        image = Image.open(data).convert("L")
    return image


def worn(mask, size, rng):
    """Letters as an old thermal printer leaves them: thin lines across or down them hardly printed."""
    strength = Image.new("L", mask.size, 255)
    draw = ImageDraw.Draw(strength)
    down = rng.random() < 0.5   # a dead dot of the head leaves a line along the paper, a slipping roll one across
    length = mask.width if down else mask.height
    at = rng.randint(0, round(size))
    while at < length:
        thick, left = max(1, round(size * rng.uniform(0.02, 0.07))), rng.randint(0, 150)
        draw.rectangle((at, 0, at + thick - 1, mask.height) if down else (0, at, mask.width, at + thick - 1), fill=left)
        at += thick + max(1, round(size * (rng.uniform(0.5, 4) if down else rng.uniform(0.25, 1))))
    return ImageChops.multiply(mask, strength)


def draw_icon(rng, split, size):
    path, icon = rng.choice(ICONS[split])
    font = ImageFont.truetype(path, max(6, round(size)))
    left, top, right, bottom = font.getbbox(icon)
    mask = Image.new("L", (max(1, right - left), max(1, bottom - top)), 0)
    ImageDraw.Draw(mask).text((-left, -top), icon, fill=255, font=font)
    return mask


def in_a_row(masks, gaps, rng):
    """Pictures side by side, with their middles at about the same height."""
    high = max(m.height for m in masks)
    row = Image.new("L", (sum(m.width for m in masks) + sum(gaps), high), 0)
    x = 0
    for m, gap in zip(masks, gaps + [0]):
        row.paste(m, (x, round((high - m.height) * rng.uniform(0.4, 0.6))))
        x += m.width + gap
    return row


def clutter(rng):
    """A bit of a picture: blots of light and dark."""
    size = (rng.randint(12, 160), rng.randint(10, 48))
    cells = (max(2, size[0] // rng.randint(3, 14)), max(2, size[1] // rng.randint(3, 14)))
    image = Image.frombytes("L", cells, rng.randbytes(cells[0] * cells[1])).resize(size, rng.choice((Image.BICUBIC, Image.BICUBIC, Image.NEAREST)))
    if rng.random() < 0.3:   # hard edges
        image = image.point([0 if v < 128 else 255 for v in range(256)]).filter(ImageFilter.GaussianBlur(0.6))
    low, high = sorted((rng.randint(0, 255), rng.randint(0, 255)))
    return image.point([round(low + (max(high, low + 30) - low) * v / 255) for v in range(256)])


def framed(image, size, ink, paper, rng):
    """The line as the label of a button or badge: in an outline, or on a filled shape on another ground."""
    side, above = round(size * rng.uniform(0.25, 0.9)), round(size * rng.uniform(0.1, 0.45))
    ground = paper if rng.random() < 0.6 else tuple(rng.randint(0, 255) for _ in range(3))
    around = rng.randint(1, 4)
    out = Image.new("RGB", (image.width + 2 * (side + around), image.height + 2 * (above + around)), ground)
    edge = tuple(round(p + (i - p) * rng.uniform(0.2, 1)) for i, p in zip(ink, paper))
    radius = rng.choice((0, 3, 5, out.height // 2))
    ImageDraw.Draw(out).rounded_rectangle((around, around, out.width - 1 - around, out.height - 1 - around), min(radius, out.height // 2 - around),
                                          fill=paper, outline=edge if ground == paper or rng.random() < 0.5 else paper, width=1 if size < 24 else rng.choice((1, 2)))
    out.paste(image, (around + side, around + above))
    if rng.random() < 0.3:   # cut close to the letters, with the frame half gone
        cut = rng.randint(0, around + above)
        out = out.crop((rng.randint(0, around + side), cut, out.width - rng.randint(0, around + side), out.height - cut))
    return out


def in_cell(mask, size, rng):
    """Short text with lines of a table around it, some of them only in part."""
    side = lambda: round(size * rng.uniform(0.25, 1.2))
    left, above, right, below = side(), max(1, side() // 2), side(), max(1, side() // 2)
    out = Image.new("L", (mask.width + left + right, mask.height + above + below), 0)
    out.paste(mask, (left, above))
    draw, thick, shade = ImageDraw.Draw(out), max(1, round(size * rng.uniform(0.04, 0.12))), rng.randint(120, 255)
    for upright, at in ((1, 0), (1, out.width - thick), (0, 0), (0, out.height - thick)):
        if rng.random() < (0.5 if upright else 0.25):
            length = out.height if upright else out.width
            part = (0, length) if rng.random() < 0.6 else sorted((rng.randint(0, length), rng.randint(0, length)))
            draw.rectangle((at, part[0], at + thick - 1, part[1]) if upright else (part[0], at, part[1], at + thick - 1), fill=shade)
    return out


def draw_line(text, font_path, rng, low=frozenset(), icons=None):
    """One line as a grayscale crop.

    The characters at the places in `low` stand low and small. With `icons`, a split, there are icons
    from it beside the text, or alone if there is no text."""
    size = rng.choice((rng.uniform(10, 18), rng.uniform(13, 26), rng.uniform(20, 48)))
    # Browsers place letters at fractions of a pixel: draw large, then reduce
    zoom = 1 if rng.random() < 0.3 else rng.choice((3, 4))
    weight = rng.choice((None, 300, 400, 500, 600, 700, 800))
    font = chars.load_font(font_path, max(8, round(size * zoom)), weight)
    spacing = 0.0
    if rng.random() < (0.5 if text.isupper() else 0.32):   # capitals are often spread out
        spacing = rng.choice((rng.uniform(-0.07, 0), rng.uniform(-0.04, 0), rng.uniform(0, 0.1), rng.uniform(0.1, 0.35))) * size * zoom
    # Some pages set words closer together or further apart than the font does
    between = rng.uniform(-0.35, 0.6) * font.getlength(" ") if " " in text and rng.random() < 0.3 else 0.0
    stroke = 0
    if zoom > 1 and rng.random() < 0.12:
        stroke = max(1, round(size * zoom / 40))   # a browser's imitation of bold

    if low:
        small = chars.load_font(font_path, max(6, round(size * zoom * rng.uniform(0.55, 0.75))), weight)
        drop = size * zoom * rng.uniform(0.08, 0.25)   # below the baseline
        starts, x = [], 0.0
        for i, c in enumerate(text):
            starts.append(x)
            x += (small if i in low else font).getlength(c)
    elif spacing or between:
        # Kerning included: each letter starts where the text before it ends
        starts = [font.getlength(text[:i + 1]) - font.getlength(text[i]) + i * spacing + text[:i].count(" ") * between
                  for i in range(len(text))]
    else:
        starts = [0]
    pieces = list(text) if low or spacing or between else [text]
    ascent, descent = font.getmetrics()
    margin = int(size * zoom)
    width = 0 if not text else int(starts[-1] + font.getlength(pieces[-1])) + 2 * margin
    if not text:
        masks = [draw_icon(rng, icons, size * zoom * rng.uniform(0.9, 1.6)) for _ in range(rng.choice((1, 1, 1, 2, 3)))]
        row = in_a_row(masks, [round(size * zoom * rng.uniform(0.3, 1.5)) for _ in masks[1:]], rng)
        width, ascent, descent = row.width + 2 * margin, row.height, 0
    mask = Image.new("L", (width, ascent + descent + 2 * margin), 0)
    if not text:
        mask.paste(row, (margin, margin))
    draw = ImageDraw.Draw(mask)
    for i, (x, piece) in enumerate(zip(starts, pieces)):
        if i in low:
            draw.text((margin + x, margin + ascent + drop), piece, fill=255, font=small, stroke_width=stroke, anchor="ls")
        else:
            draw.text((margin + x, margin), piece, fill=255, font=font, stroke_width=stroke)
    if rng.random() < 0.08:   # imitation of italic
        slant = rng.uniform(0.1, 0.25)
        mask = mask.transform(mask.size, Image.AFFINE, (1, slant, -slant * (margin + ascent), 0, 1, 0), Image.BILINEAR)
    box = mask.getbbox()
    if not box:
        return None

    if icons and text:
        masks, gaps = [mask.crop(box)], []
        for place in rng.choice(((0,), (0,), (0,), (1,), (1,), (0, 1))):
            icon = draw_icon(rng, icons, size * zoom * rng.uniform(0.7, 1.6))
            masks.insert(0 if place == 0 else len(masks), icon)
            gaps.insert(0 if place == 0 else len(gaps), round(size * zoom * rng.uniform(0.2, 1.0)))
        row = in_a_row(masks, gaps, rng)
        mask = Image.new("L", (row.width + 2 * margin, row.height + 2 * margin), 0)
        mask.paste(row, (margin, margin))
        box = mask.getbbox()

    underlined = not icons and rng.random() < 0.13
    if underlined:
        y = margin + ascent + round(size * zoom * rng.uniform(0.05, 0.2))
        thick = max(1, round(size * zoom * rng.uniform(0.04, 0.09)))
        line = ImageDraw.Draw(mask)
        if rng.random() < 0.5:   # browsers leave gaps around descenders
            hole = mask.crop((0, y - thick, mask.width, y + 2 * thick)).filter(ImageFilter.MaxFilter(2 * thick + 1))
            strip = Image.new("L", (mask.width, thick), 0)
            ImageDraw.Draw(strip).rectangle((box[0], 0, box[2], thick), fill=255)
            strip.paste(0, (0, 0), hole.crop((0, thick, mask.width, 2 * thick)))
            mask.paste(255, (0, y), strip)
        else:
            line.rectangle((box[0], y, box[2], y + thick - 1), fill=255)
        box = mask.getbbox()

    if text and not icons and rng.random() < STRUCK_SHARE:
        y, thick = round(margin + ascent - size * zoom * rng.uniform(0.2, 0.36)), max(1, round(size * zoom * rng.uniform(0.04, 0.08)))
        over = round(size * zoom * rng.uniform(0, 0.15))
        ImageDraw.Draw(mask).rectangle((box[0] - over, y, box[2] + over, y + thick - 1), fill=255)
        box = mask.getbbox()
    elif text and not icons and rng.random() < NEIGHBOUR_SHARE:
        # What a crop of a dense page keeps of the next line: too little to read
        other = Image.new("L", mask.size, 0)
        ImageDraw.Draw(other).text((margin, margin), " ".join(rng.choice(COMMON) for _ in range(1 + len(text) // 5)), fill=255, font=font)
        ink = other.crop((box[0], 0, box[2], mask.height)).getbbox()
        if ink:
            tall = ink[3] - ink[1]
            part, gap = max(1, round(tall * rng.uniform(0.08, 0.3))), max(1, round(size * zoom * rng.uniform(0.08, 0.3)))
            if rng.random() < 0.5 and box[1] - gap - part >= 0:
                mask.paste(other.crop((box[0], ink[3] - part, box[2], ink[3])), (box[0], box[1] - gap - part))
            elif box[3] + gap + part <= mask.height:
                mask.paste(other.crop((box[0], ink[1], box[2], ink[1] + part)), (box[0], box[3] + gap))
            box = mask.getbbox()

    camera = rng.random() < 0.3
    if camera and text and rng.random() < WORN_SHARE:
        mask = worn(mask, size * zoom, rng)
    pads = [rng.uniform(0, 5) * zoom for _ in range(4)]
    box = (max(0, int(box[0] - pads[0])), max(0, int(box[1] - pads[1])),
           min(mask.width, int(box[2] + pads[2])), min(mask.height, int(box[3] + pads[3])))
    mask = mask.crop(box)
    if camera and text and len(text) < 8 and rng.random() < GRID_SHARE:
        mask = in_cell(mask, size * zoom, rng)
    if zoom > 1:
        stretch = rng.uniform(0.85, 1.15) if rng.random() < 0.3 else 1.0
        mask = mask.resize((max(4, round(mask.width * stretch / zoom)), max(6, round(mask.height / zoom))), Image.BOX)

    ink, paper = random_colours(rng)
    if camera and rng.random() < 0.8:   # mostly dark ink on light paper
        paper = tuple(rng.randint(150, 250) for _ in range(3))
        ink = tuple(rng.randint(0, 80) for _ in range(3))
    background = Image.new("RGB", mask.size, paper)
    if rng.random() < 0.15:   # gradients and photographs
        other = tuple(min(255, max(0, c + rng.randint(-60, 60))) for c in paper)
        if rng.random() < 0.5:
            shade = Image.linear_gradient("L").rotate(rng.choice((0, 90, 180, 270))).resize(mask.size)
        else:
            shade = Image.frombytes("L", (12, 3), rng.randbytes(36)).resize(mask.size, Image.BICUBIC)
        background = Image.composite(Image.new("RGB", mask.size, other), background, shade)
    if not camera and rng.random() < PICTURE_SHARE:
        cells = (rng.randint(2, max(3, mask.width // 5)), rng.randint(2, max(3, mask.height // 4)))
        shade = Image.frombytes("L", cells, rng.randbytes(cells[0] * cells[1])).resize(mask.size, Image.BICUBIC)
        # At most half of the way to the colour of the letters, so that they can still be read
        near = tuple(round(p + (i - p) * rng.uniform(0.2, 0.55)) for i, p in zip(ink, paper))
        background = Image.composite(Image.new("RGB", mask.size, near), background, shade)
    image = Image.composite(Image.new("RGB", mask.size, ink), background, mask)
    if text and len(text) < 40 and rng.random() < FRAME_SHARE:
        image = framed(image, size, ink, paper, rng)
    if rng.random() < 0.08:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.7)))
    image = image.convert("L")
    if camera and min(image.size) > 8:
        return photograph(image, size, rng)
    if rng.random() < 0.08:
        noise = grain(image.size, rng.uniform(4, 16), rng)
        image = Image.blend(image, noise, 0.12)
    kind = rng.random()
    if kind < 0.06 and text and image.height > 14:   # a small picture shown larger
        less = max(rng.uniform(9, 13) / size, 0.35)
        if less < 0.9:
            small = image.resize((max(4, round(image.width * less)), max(6, round(image.height * less))), Image.BOX)
            image = small.resize(image.size, rng.choice((Image.BILINEAR, Image.BICUBIC, Image.NEAREST)))
    elif kind < 0.16 and min(image.size) > 8:   # screenshots are often sent as JPEG
        data = io.BytesIO()
        image.save(data, "JPEG", quality=rng.randint(15, 80))
        image = Image.open(data).convert("L")
    return image


def draw_chunk(job):
    split, chunk, count, seed = job
    rng = random.Random(f"{seed}-{split}-{chunk}")
    out = []
    while len(out) < count:
        path, has_lower, known = rng.choice(FONTS[split])
        kind, low, icons = rng.random(), frozenset(), None
        if ICONS[split] and rng.random() < ICON_BESIDE_SHARE:
            icons = split
        empty = rng.random()
        if kind < CODE_SHARE and has_lower:
            if rng.random() < 0.6:
                path, has_lower, known = rng.choice([f for f in FONTS[split] if "mono" in f[0].lower() or "code" in f[0].lower()] or FONTS[split])
            text = code_text(rng)
            shown = typeset(text, rng) if rng.random() < 0.1 else text
        elif kind < CODE_SHARE + FORMULA_SHARE and has_lower:
            text, low = formula_text(rng)
            shown = text
        else:
            text = random_text(rng)
            shown = typeset(text, rng)
        if not has_lower:
            text, shown = text.upper(), shown.upper()
        if not set(shown) <= known:
            shown = text
        if not set(shown) <= known:   # keep what the font has
            text, low = " ".join("".join(c if c in known else " " for c in text).split()), frozenset()
            shown = text
        if not text:
            continue
        if empty < ICON_ALONE_SHARE and ICONS[split]:
            text = shown = ""
            icons, low = split, frozenset()
        if empty > 1 - CLUTTER_SHARE:
            text, image = "", clutter(rng)
        else:
            image = draw_line(shown, path, rng, low, icons)
        if image is None or image.width > 2000 or image.width < 3:
            continue
        data = text.encode("cp1252")
        out.append(struct.pack("<HHH", image.width, image.height, len(data)) + data + image.tobytes())
    return b"".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", default="IO/lines")
    parser.add_argument("--train", type=int, default=480000, help="number of training lines")
    parser.add_argument("--val", type=int, default=2000, help="number of validation lines")
    parser.add_argument("--real", help="folder with lines from tools/realLines.py, to add to these")
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    if not os.path.exists(DICTIONARY):
        parser.error(f"{DICTIONARY} is missing: install a list of English words (on Ubuntu, the package wamerican)")
    if args.real and not os.path.exists(os.path.join(args.real, "val.lines")):
        parser.error(f"{args.real} has no val.lines: make it with tools/realLines.py")

    DICTIONARY_WORDS.extend(load_words())
    DICTIONARY_WORDS_PT.extend(load_portuguese())
    WITH_RARE.update({c: [w for w in DICTIONARY_WORDS_PT if c in w] for c in set(RARE.lower()) if c.isalpha()})
    CODE_LINES.extend(load_code())
    FONTS.update(find_fonts())
    ICONS.update(find_icons())
    print({split: f"{len(found)} fonts, {sum(not low for _, low, _ in found)} without lower case" for split, found in FONTS.items()})
    print({split: f"{len(found)} icons" for split, found in ICONS.items()})
    os.makedirs(args.output, exist_ok=True)
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for split, total in (("val", args.val), ("train", args.train)):
            jobs = [(split, i, min(500, total - i * 500), args.seed) for i in range((total + 499) // 500)]
            with open(os.path.join(args.output, f"{split}.lines"), "wb") as f:
                f.write(b"LINE" + struct.pack("<i", total))
                for data in pool.imap(draw_chunk, jobs):
                    f.write(data)
                if args.real:
                    with open(os.path.join(args.real, f"{split}.lines"), "rb") as real:
                        more = struct.unpack("<4xi", real.read(8))[0]
                        shutil.copyfileobj(real, f)
                    total += more
                    f.seek(4)
                    f.write(struct.pack("<i", total))
            print(f"Wrote {total} lines to {f.name}")


if __name__ == "__main__":
    main()
