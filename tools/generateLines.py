#!/usr/bin/env python3
"""Draw labelled lines of text the way web pages show them, to train the line reader.

Writes IO/lines/train.lines and val.lines (format: headers/dataset/LineDataset.h). Lines are English
and Portuguese words, numbers, punctuation and bits of code, in many fonts, weights, sizes and
colours. Fonts held out for validation only appear in val.lines; those held out for testing appear in
neither. Portuguese words come from the dictionary of LibreOffice, downloaded once to IO/fonts.

    python3 tools/downloadFonts.py
    python3 tools/generateLines.py --train 480000
    ./miniAI train --lines IO/lines
"""
import argparse
import glob
import hashlib
import io
import multiprocessing
import os
import random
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
PORTUGUESE = os.path.join(chars.FONT_DIR, "pt_PT.dic")
PORTUGUESE_URL = ("https://raw.githubusercontent.com/LibreOffice/dictionaries/"
                  "fe49c662796b47cb19732d18114610a58848f5cb/pt_PT/pt_PT.dic")
PORTUGUESE_SHA = "e29ba2d7aa8a2ad43e9cb46ac6473064b661545c87002aea90e18899d98d3cc9"

DICTIONARY_WORDS = []
DICTIONARY_WORDS_PT = []
FONTS = {}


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


def drawable(path):
    """The characters a font really has: others would show as empty boxes."""
    with TTFont(path, fontNumber=0, lazy=True) as f:
        mapped = f.getBestCmap() or {}
    font = chars.load_font(path, 40)
    return frozenset(c for c in CHARACTERS + VARIANTS if c == " " or (ord(c) in mapped and font.getmask(c, "L").getbbox()))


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


def random_word(rng, portuguese=False):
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


def random_text(rng):
    if rng.random() < 0.08:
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
    image = image.filter(ImageFilter.GaussianBlur(size * rng.uniform(0.015, 0.075)))
    if rng.random() < 0.4:   # the hand moved
        weights = [0] * 25
        dx, dy = rng.choice(((1, 0), (0, 1), (1, 1), (1, -1)))
        for i in (-1, 0, 1) if size < 30 else (-2, -1, 0, 1, 2):
            weights[12 + i * dx + 5 * i * dy] = 1
        image = image.filter(ImageFilter.Kernel((5, 5), weights))
    fade = rng.uniform(0.35, 1)   # dim light: ink and paper come closer
    image = image.point([round(paper + (v - paper) * fade) for v in range(256)])
    noise = Image.effect_noise(image.size, (high - low) * fade * rng.uniform(0.01, 0.1))
    image = ImageChops.add(image, noise, 1, -128)
    if rng.random() < 0.7:
        data = io.BytesIO()
        image.save(data, "JPEG", quality=rng.randint(35, 90))
        image = Image.open(data).convert("L")
    return image


def draw_line(text, font_path, rng):
    """One line as a grayscale crop."""
    size = rng.choice((rng.uniform(10, 18), rng.uniform(13, 26), rng.uniform(20, 48)))
    # Browsers place letters at fractions of a pixel: draw large, then reduce
    zoom = 1 if rng.random() < 0.3 else rng.choice((3, 4))
    font = chars.load_font(font_path, max(8, round(size * zoom)), rng.choice((None, 300, 400, 500, 600, 700, 800)))
    spacing = 0.0
    if rng.random() < (0.5 if text.isupper() else 0.32):   # capitals are often spread out
        spacing = rng.choice((rng.uniform(-0.07, 0), rng.uniform(-0.04, 0), rng.uniform(0, 0.1), rng.uniform(0.1, 0.35))) * size * zoom
    # Some pages set words closer together or further apart than the font does
    between = rng.uniform(-0.35, 0.6) * font.getlength(" ") if " " in text and rng.random() < 0.3 else 0.0
    stroke = 0
    if zoom > 1 and rng.random() < 0.12:
        stroke = max(1, round(size * zoom / 40))   # a browser's imitation of bold

    if spacing or between:
        # Kerning included: each letter starts where the text before it ends
        starts = [font.getlength(text[:i + 1]) - font.getlength(text[i]) + i * spacing + text[:i].count(" ") * between
                  for i in range(len(text))]
    else:
        starts = [0]
    pieces = list(text) if spacing or between else [text]
    ascent, descent = font.getmetrics()
    margin = int(size * zoom)
    width = int(starts[-1] + font.getlength(pieces[-1])) + 2 * margin
    mask = Image.new("L", (width, ascent + descent + 2 * margin), 0)
    draw = ImageDraw.Draw(mask)
    for x, piece in zip(starts, pieces):
        draw.text((margin + x, margin), piece, fill=255, font=font, stroke_width=stroke)
    if rng.random() < 0.08:   # imitation of italic
        slant = rng.uniform(0.1, 0.25)
        mask = mask.transform(mask.size, Image.AFFINE, (1, slant, -slant * (margin + ascent), 0, 1, 0), Image.BILINEAR)
    box = mask.getbbox()
    if not box:
        return None

    underlined = rng.random() < 0.13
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

    pads = [rng.uniform(0, 5) * zoom for _ in range(4)]
    box = (max(0, int(box[0] - pads[0])), max(0, int(box[1] - pads[1])),
           min(mask.width, int(box[2] + pads[2])), min(mask.height, int(box[3] + pads[3])))
    mask = mask.crop(box)
    if zoom > 1:
        stretch = rng.uniform(0.85, 1.15) if rng.random() < 0.3 else 1.0
        mask = mask.resize((max(4, round(mask.width * stretch / zoom)), max(6, round(mask.height / zoom))), Image.BOX)

    ink, paper = random_colours(rng)
    camera = rng.random() < 0.3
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
    image = Image.composite(Image.new("RGB", mask.size, ink), background, mask)
    if rng.random() < 0.08:
        image = image.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 0.7)))
    image = image.convert("L")
    if camera and min(image.size) > 8:
        return photograph(image, size, rng)
    if rng.random() < 0.08:
        noise = Image.effect_noise(image.size, rng.uniform(4, 16))
        image = Image.blend(image, noise, 0.12)
    return image


def draw_chunk(job):
    split, chunk, count, seed = job
    rng = random.Random(f"{seed}-{split}-{chunk}")
    out = []
    while len(out) < count:
        path, has_lower, known = rng.choice(FONTS[split])
        text = random_text(rng)
        if not has_lower:
            text = text.upper()
        shown = typeset(text, rng)
        if not set(shown) <= known:
            shown = text
        if not set(shown) <= known:   # keep what the font has
            text = shown = " ".join("".join(c if c in known else " " for c in text).split())
        if not text:
            continue
        image = draw_line(shown, path, rng)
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
    parser.add_argument("--jobs", type=int, default=os.cpu_count())
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    DICTIONARY_WORDS.extend(load_words())
    DICTIONARY_WORDS_PT.extend(load_portuguese())
    FONTS.update(find_fonts())
    print({split: f"{len(found)} fonts, {sum(not low for _, low, _ in found)} without lower case" for split, found in FONTS.items()})
    os.makedirs(args.output, exist_ok=True)
    with multiprocessing.get_context("fork").Pool(args.jobs) as pool:
        for split, total in (("val", args.val), ("train", args.train)):
            jobs = [(split, i, min(500, total - i * 500), args.seed) for i in range((total + 499) // 500)]
            with open(os.path.join(args.output, f"{split}.lines"), "wb") as f:
                f.write(b"LINE" + struct.pack("<i", total))
                for data in pool.imap(draw_chunk, jobs):
                    f.write(data)
            print(f"Wrote {total} lines to {f.name}")


if __name__ == "__main__":
    main()
