"""
Convert research/CANONICAL_CONTROL.md into a formatted Word document.

Renders headings, bold/italic, tables, lists, code blocks and blockquotes as
native Word elements. LaTeX math (\\(...\\), \\[...\\], \\begin{equation}...)
is converted into readable Unicode/formatted text: Greek letters and
operators are mapped to Unicode symbols, \\frac{a}{b} becomes (a)/(b),
subscripts/superscripts become real Word sub/superscript runs, and
\\boxed{...} display equations get an actual paragraph border box.

This does not require pandoc or Microsoft Office; it only needs
python-docx (already installed in this environment).
"""
import re
import sys
import copy
from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

SRC = r"C:\amttp\research\CANONICAL_CONTROL.md"
OUT = r"C:\amttp\research\CANONICAL_CONTROL.docx"

MATH_FONT = "Cambria Math"
BODY_FONT = "Calibri"
MONO_FONT = "Consolas"

# ---------------------------------------------------------------------------
# LaTeX -> run-list math converter
# ---------------------------------------------------------------------------

GREEK = {
    'alpha': 'α', 'beta': 'β', 'gamma': 'γ', 'Gamma': 'Γ', 'delta': 'δ',
    'Delta': 'Δ', 'epsilon': 'ϵ', 'varepsilon': 'ε', 'zeta': 'ζ', 'eta': 'η',
    'theta': 'θ', 'Theta': 'Θ', 'vartheta': 'ϑ', 'iota': 'ι', 'kappa': 'κ',
    'lambda': 'λ', 'Lambda': 'Λ', 'mu': 'μ', 'nu': 'ν', 'xi': 'ξ', 'Xi': 'Ξ',
    'pi': 'π', 'Pi': 'Π', 'rho': 'ρ', 'varrho': 'ϱ', 'sigma': 'σ',
    'Sigma': 'Σ', 'tau': 'τ', 'upsilon': 'υ', 'phi': 'φ', 'varphi': 'φ',
    'Phi': 'Φ', 'chi': 'χ', 'psi': 'ψ', 'Psi': 'Ψ', 'omega': 'ω',
    'Omega': 'Ω', 'ell': 'ℓ',
}

SYMBOLS = {
    'le': '≤', 'leq': '≤', 'ge': '≥', 'geq': '≥', 'ne': '≠', 'neq': '≠',
    'approx': '≈', 'equiv': '≡', 'propto': '∝', 'times': '×', 'cdot': '·',
    'pm': '±', 'mp': '∓', 'infty': '∞', 'in': '∈', 'notin': '∉',
    'subset': '⊂', 'subseteq': '⊆', 'supset': '⊃', 'cup': '∪', 'cap': '∩',
    'forall': '∀', 'exists': '∃', 'partial': '∂', 'nabla': '∇', 'int': '∫',
    'sum': '∑', 'prod': '∏', 'to': '→', 'rightarrow': '→',
    'longrightarrow': '⟶', 'Rightarrow': '⇒', 'leftrightarrow': '↔',
    'Leftrightarrow': '⇔', 'iff': '⇔', 'setminus': '∖', 'emptyset': '∅',
    'varnothing': '∅', 'succ': '≻', 'succeq': '⪰', 'prec': '≺',
    'preceq': '⪯', 'perp': '⊥', 'wedge': '∧', 'vee': '∨', 'langle': '⟨',
    'rangle': '⟩', 'vert': '|', 'Vert': '‖', 'mid': '|', 'colon': ':',
    'ldots': '…', 'cdots': '⋯', 'dots': '…', 'star': '⋆', 'circ': '∘',
    'oplus': '⊕', 'otimes': '⊗', 'sim': '∼', 'simeq': '≃', 'cong': '≅',
    'top': 'T', 'bot': '⊥', 'S': '§', 'parallel': '∥', 'leftarrow': '←',
    'mapsto': '↦', 'Longrightarrow': '⟹', 'lvert': '|', 'rvert': '|',
    'lVert': '‖', 'rVert': '‖',
}

NOOP_MACROS = {'rm', 'it', 'bf', 'sl', 'em', 'normalfont', 'displaystyle'}

FUNCWORDS = {'min', 'max', 'inf', 'sup', 'exp', 'log', 'ln', 'sin', 'cos',
             'tan', 'arg', 'sign', 'sgn', 'det', 'dim', 'rank', 'ker',
             'Vol'}

COMBINING = {
    'widehat': '\u0302', 'hat': '\u0302', 'bar': '\u0305',
    'overline': '\u0305', 'tilde': '\u0303', 'widetilde': '\u0303',
    'vec': '\u20d7', 'dot': '\u0307', 'ddot': '\u0308',
}

SUB_MARK_S, SUB_MARK_E = '\x01', '\x02'
SUP_MARK_S, SUP_MARK_E = '\x03', '\x04'


def _find_matching_brace(s, start):
    """s[start] == '{'; return index of matching '}'."""
    depth = 0
    i = start
    while i < len(s):
        if s[i] == '{':
            depth += 1
        elif s[i] == '}':
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return len(s) - 1


def _take_group(s, i):
    """At position i, take a '{...}' group or a single atom (char or \\word).
    Returns (content_str, next_index)."""
    if i >= len(s):
        return '', i
    if s[i] == '{':
        end = _find_matching_brace(s, i)
        return s[i + 1:end], end + 1
    if s[i] == '\\':
        m = re.match(r'\\[a-zA-Z]+', s[i:])
        if m:
            return s[i:i + m.end()], i + m.end()
        return s[i:i + 2], i + 2
    return s[i], i + 1


def convert_math(s):
    """Recursively convert a LaTeX math string into a plain string with
    embedded \\x01..\\x02 (subscript) / \\x03..\\x04 (superscript) markers."""
    out = []
    i = 0
    n = len(s)
    while i < n:
        c = s[i]
        if c == '\\':
            m = re.match(r'\\([a-zA-Z]+)', s[i:])
            if m:
                word = m.group(1)
                j = i + m.end()
                # skip a following single space (LaTeX macro spacing)
                if word in ('frac', 'dfrac', 'tfrac'):
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    b, j3 = _take_group(s, _skip_ws(s, j2))
                    out.append('(' + convert_math(a) + ')/(' + convert_math(b) + ')')
                    i = j3
                    continue
                if word == 'sqrt':
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    out.append('\u221a(' + convert_math(a) + ')')
                    i = j2
                    continue
                if word == 'boxed':
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    out.append('\u27e6' + convert_math(a) + '\u27e7')
                    i = j2
                    continue
                if word in ('mathrm', 'mathbf', 'text', 'operatorname',
                            'textrm', 'mathsf', 'mbox'):
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    out.append(convert_math(a))
                    i = j2
                    continue
                if word in ('mathcal', 'mathbb', 'mathfrak', 'boldsymbol',
                            'mathit'):
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    inner = convert_math(a)
                    if word == 'mathbb' and inner == 'R':
                        inner = '\u211d'
                    elif word == 'mathbb' and inner == 'N':
                        inner = '\u2115'
                    elif word == 'mathbb' and inner == 'Z':
                        inner = '\u2124'
                    out.append(inner)
                    i = j2
                    continue
                if word in COMBINING:
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    inner = convert_math(a)
                    if inner:
                        inner = inner[:-1] + inner[-1] + COMBINING[word]
                    out.append(inner)
                    i = j2
                    continue
                if word in ('left', 'right', 'Bigl', 'Bigr', 'bigl', 'bigr',
                            'Big', 'big', 'Bigm', 'bigm', 'displaystyle',
                            'limits', 'nolimits'):
                    i = _skip_ws(s, j)
                    continue
                if word in NOOP_MACROS:
                    i = _skip_ws(s, j)
                    continue
                if word in ('qquad', 'quad'):
                    out.append('\u2002\u2002' if word == 'qquad' else '\u2002')
                    i = j
                    continue
                if word == 'begin' or word == 'end':
                    # e.g. \begin{cases}/\end{cases} slipped in inline; skip the tag
                    a, j2 = _take_group(s, _skip_ws(s, j))
                    i = j2
                    continue
                if word in GREEK:
                    out.append(GREEK[word])
                    i = j
                    continue
                if word in SYMBOLS:
                    out.append(SYMBOLS[word])
                    i = j
                    continue
                if word in FUNCWORDS:
                    out.append(word)
                    i = j
                    continue
                # unknown macro: drop backslash, keep the word
                out.append(word)
                i = j
                continue
            else:
                # \{  \}  \|  (escaped literal braces / norm bars)
                if i + 1 < n and s[i + 1] == '{':
                    out.append('{')
                    i += 2
                    continue
                if i + 1 < n and s[i + 1] == '}':
                    out.append('}')
                    i += 2
                    continue
                if i + 1 < n and s[i + 1] == '|':
                    out.append('\u2016')
                    i += 2
                    continue
                # \, \; \! \  \\ etc.
                if i + 1 < n and s[i + 1] in ',;! ':
                    out.append(' ')
                    i += 2
                    continue
                if i + 1 < n and s[i + 1] == '\\':
                    out.append('\n')
                    i += 2
                    continue
                i += 1
                continue
        if c == '_':
            a, j2 = _take_group(s, i + 1)
            out.append(SUB_MARK_S + convert_math(a) + SUB_MARK_E)
            i = j2
            continue
        if c == '^':
            a, j2 = _take_group(s, i + 1)
            out.append(SUP_MARK_S + convert_math(a) + SUP_MARK_E)
            i = j2
            continue
        if c in '{}':
            i += 1
            continue
        if c == '&':
            out.append('\t')
            i += 1
            continue
        out.append(c)
        i += 1
    return ''.join(out)


def _skip_ws(s, i):
    while i < len(s) and s[i] == ' ':
        i += 1
    return i


def split_cases(latex):
    """If latex is (after stripping an optional outer \\boxed{}) a
    \\begin{cases}...\\end{cases} block, return list of (expr, cond) pairs of
    raw-latex strings. Else return None."""
    m = re.search(r'\\begin\{cases\}(.*)\\end\{cases\}', latex, re.S)
    if not m:
        return None
    body = m.group(1)
    rows = re.split(r'\\\\', body)
    pairs = []
    for row in rows:
        row = row.strip()
        if not row:
            continue
        parts = row.split('&')
        expr = parts[0].strip()
        cond = parts[1].strip() if len(parts) > 1 else ''
        pairs.append((expr, cond))
    return pairs


def _parse_marked(text, pos, sub, sup, runs):
    buf = ''
    n = len(text)
    while pos[0] < n:
        c = text[pos[0]]
        if c == SUB_MARK_S:
            if buf:
                runs.append((buf, sub, sup))
                buf = ''
            pos[0] += 1
            _parse_marked(text, pos, True, sup, runs)
            continue
        if c == SUB_MARK_E:
            if buf:
                runs.append((buf, sub, sup))
                buf = ''
            pos[0] += 1
            return
        if c == SUP_MARK_S:
            if buf:
                runs.append((buf, sub, sup))
                buf = ''
            pos[0] += 1
            _parse_marked(text, pos, sub, True, runs)
            continue
        if c == SUP_MARK_E:
            if buf:
                runs.append((buf, sub, sup))
                buf = ''
            pos[0] += 1
            return
        buf += c
        pos[0] += 1
    if buf:
        runs.append((buf, sub, sup))


def runs_from_marked(text):
    """Split a string containing SUB/SUP markers into (text, sub, sup) runs."""
    runs = []
    _parse_marked(text, [0], False, False, runs)
    return runs


# ---------------------------------------------------------------------------
# Word helpers
# ---------------------------------------------------------------------------

def add_math_runs(paragraph, latex, size=11, color=None, bold=False):
    marked = convert_math(latex)
    for text, sub, sup in runs_from_marked(marked):
        if text == '':
            continue
        run = paragraph.add_run(text)
        run.font.name = MATH_FONT
        run.font.italic = True
        run.font.bold = bold
        run.font.size = Pt(size - 1) if (sub or sup) else Pt(size)
        run.font.subscript = sub
        run.font.superscript = sup
        if color:
            run.font.color.rgb = color


def set_cell_shading(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)


def set_paragraph_box_border(paragraph, color='4472C4', sz=8):
    pPr = paragraph._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    for edge in ('top', 'left', 'bottom', 'right'):
        el = OxmlElement(f'w:{edge}')
        el.set(qn('w:val'), 'single')
        el.set(qn('w:sz'), str(sz))
        el.set(qn('w:space'), '4')
        el.set(qn('w:color'), color)
        pBdr.append(el)
    pPr.append(pBdr)
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), 'F2F5FC')
    pPr.append(shd)


def add_page_break(doc):
    doc.add_page_break()


def add_display_math(doc, latex, numbered=False):
    latex = latex.strip()
    boxed = False
    m = re.match(r'^\\boxed\{(.*)\}$', latex, re.S)
    if m and _find_matching_brace('\\boxed{' + m.group(1) + '}', 7) == len('\\boxed{' + m.group(1) + '}') - 1:
        # confirm the boxed{...} spans the whole string
        boxed = True
        latex = m.group(1)

    cases = split_cases(latex)
    if cases is not None:
        prefix_m = re.match(r'^(.*?)=\s*\\begin\{cases\}', latex, re.S)
        lhs = prefix_m.group(1).strip() if prefix_m else ''
        if lhs:
            p = doc.add_paragraph()
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            add_math_runs(p, lhs + ' =')
            if boxed:
                set_paragraph_box_border(p)
        for expr, cond in cases:
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.5)
            p.paragraph_format.space_after = Pt(2)
            r = p.add_run('\u2022 ')
            r.font.name = MATH_FONT
            add_math_runs(p, expr)
            if cond:
                r2 = p.add_run('   if   ')
                r2.font.name = BODY_FONT
                r2.font.italic = True
                r2.font.size = Pt(10)
                add_math_runs(p, cond, size=10)
        return

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(6)
    add_math_runs(p, latex, size=12)
    if boxed:
        set_paragraph_box_border(p)


INLINE_MATH_RE = re.compile(r'\\\((.+?)\\\)', re.S)
BOLD_RE = re.compile(r'\*\*(.+?)\*\*')
ITAL_RE = re.compile(r'(?<!\*)\*([^*]+)\*(?!\*)')
CODE_RE = re.compile(r'`([^`]+)`')


TEXT_ESCAPES = {
    '\\S': '\u00a7', '\\_': '_', '\\%': '%', '\\&': '&', '\\#': '#',
    '\\$': '$', '\\{': '{', '\\}': '}', '\\*': '*',
}
TEXT_ESCAPE_RE = re.compile('|'.join(re.escape(k) for k in TEXT_ESCAPES))


def _clean_text(val):
    val = TEXT_ESCAPE_RE.sub(lambda m: TEXT_ESCAPES[m.group(0)], val)
    val = val.replace('---', '\u2014').replace('--', '\u2013')
    return val


def _add_inline_tokens(paragraph, text, base_size, bold=False, italic=False):
    """Recursively tokenize bold/italic/code/math spans so that math can
    appear nested inside bold or italic markdown."""
    tokens = []
    pos = 0
    pattern = re.compile(r'(\\\(.+?\\\))|(\*\*.+?\*\*)|(`[^`]+`)|(\*[^*]+\*)')
    for m in pattern.finditer(text):
        if m.start() > pos:
            tokens.append(('text', text[pos:m.start()]))
        g = m.group(0)
        if g.startswith('\\('):
            tokens.append(('math', g[2:-2]))
        elif g.startswith('**'):
            tokens.append(('bold', g[2:-2]))
        elif g.startswith('`'):
            tokens.append(('code', g[1:-1]))
        else:
            tokens.append(('ital', g[1:-1]))
        pos = m.end()
    if pos < len(text):
        tokens.append(('text', text[pos:]))

    for kind, val in tokens:
        if val == '':
            continue
        if kind == 'text':
            run = paragraph.add_run(_clean_text(val))
            run.font.name = BODY_FONT
            run.font.size = Pt(base_size)
            run.font.bold = bold
            run.font.italic = italic
        elif kind == 'bold':
            _add_inline_tokens(paragraph, val, base_size, bold=True, italic=italic)
        elif kind == 'ital':
            _add_inline_tokens(paragraph, val, base_size, bold=bold, italic=True)
        elif kind == 'code':
            run = paragraph.add_run(val)
            run.font.name = MONO_FONT
            run.font.size = Pt(base_size - 1)
            run.font.bold = bold
        elif kind == 'math':
            add_math_runs(paragraph, val, size=base_size, bold=bold)


def add_inline_markdown(paragraph, text, base_size=11):
    """Parse **bold**, *italic*, `code`, and \\(...\\) inline math within a
    paragraph and add appropriately styled runs."""
    _add_inline_tokens(paragraph, text, base_size)


HEADING_RE = re.compile(r'^(#{1,4})\s+(.*)$')
TABLE_ROW_RE = re.compile(r'^\|(.+)\|\s*$')
TABLE_SEP_RE = re.compile(r'^\|[\s:|-]+\|\s*$')
BULLET_RE = re.compile(r'^(\s*)-\s+(.*)$')
NUM_RE = re.compile(r'^(\s*)\d+\.\s+(.*)$')
BLOCKQUOTE_RE = re.compile(r'^>\s?(.*)$')


def parse_table_row(line):
    inner = line.strip()[1:-1]
    cells = []
    buf = ''
    depth = 0
    i = 0
    while i < len(inner):
        c = inner[i]
        if c == '\\' and i + 1 < len(inner):
            buf += c + inner[i + 1]
            i += 2
            continue
        if c == '|':
            cells.append(buf.strip())
            buf = ''
        else:
            buf += c
        i += 1
    cells.append(buf.strip())
    return cells


def add_table(doc, rows):
    ncols = len(rows[0])
    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for ridx, row in enumerate(rows):
        for cidx in range(ncols):
            cell = table.rows[ridx].cells[cidx]
            text = row[cidx] if cidx < len(row) else ''
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(2)
            if ridx == 0:
                set_cell_shading(cell, '2F5496')
                run_p = p
                # header: bold white text, still allow math
                add_inline_markdown_colored(run_p, text, bold=True,
                                             color=RGBColor(0xFF, 0xFF, 0xFF),
                                             base_size=10)
            else:
                if ridx % 2 == 0:
                    set_cell_shading(cell, 'F2F5FC')
                add_inline_markdown(p, text, base_size=10)


def add_inline_markdown_colored(paragraph, text, bold=False, color=None,
                                 base_size=11):
    add_inline_markdown(paragraph, text, base_size=base_size)
    for run in paragraph.runs:
        if bold:
            run.font.bold = True
        if color:
            run.font.color.rgb = color


def add_code_block(doc, lines):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.3)
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), 'F0F0F0')
    pPr.append(shd)
    for i, line in enumerate(lines):
        if i > 0:
            p.add_run().add_break()
        run = p.add_run(line if line else ' ')
        run.font.name = MONO_FONT
        run.font.size = Pt(9.5)


def main():
    with open(SRC, encoding='utf-8') as f:
        lines = f.read().split('\n')

    doc = Document()
    style = doc.styles['Normal']
    style.font.name = BODY_FONT
    style.font.size = Pt(11)

    sec = doc.sections[0]
    sec.left_margin = Inches(1)
    sec.right_margin = Inches(1)
    sec.top_margin = Inches(0.9)
    sec.bottom_margin = Inches(0.9)

    i = 0
    n = len(lines)
    first_h1 = True
    in_code = False
    code_buf = []

    while i < n:
        line = lines[i]

        # fenced code block
        if line.strip().startswith('```'):
            in_code = not in_code
            if not in_code:
                add_code_block(doc, code_buf)
                code_buf = []
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()

        if stripped == '':
            i += 1
            continue

        if stripped == '---':
            i += 1
            continue

        # display math: \[ ... \]  or \begin{equation} ... \end{equation}
        if stripped.startswith('\\['):
            buf = [line]
            while not lines[i].rstrip().endswith('\\]') and i < n - 1:
                i += 1
                buf.append(lines[i])
            full = '\n'.join(buf)
            latex = re.sub(r'^\\\[', '', full.strip())
            latex = re.sub(r'\\\]$', '', latex)
            add_display_math(doc, latex)
            i += 1
            continue

        if stripped.startswith('\\begin{equation}'):
            buf = []
            i += 1
            while i < n and '\\end{equation}' not in lines[i]:
                buf.append(lines[i])
                i += 1
            latex = '\n'.join(buf)
            add_display_math(doc, latex)
            i += 1  # skip \end{equation} line
            continue

        # headings
        hm = HEADING_RE.match(line)
        if hm:
            level = len(hm.group(1))
            text = hm.group(2).strip()
            if level == 1:
                if not first_h1:
                    add_page_break(doc)
                first_h1 = False
                h = doc.add_heading(level=0)
                add_inline_markdown(h, text, base_size=26)
                for r in h.runs:
                    r.font.size = Pt(24)
                    r.font.bold = True
                    r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
            elif level == 2:
                if 'Part' in text and text.strip().startswith('Part'):
                    add_page_break(doc)
                h = doc.add_heading(level=1)
                add_inline_markdown(h, text, base_size=18)
                for r in h.runs:
                    r.font.size = Pt(16)
                    r.font.color.rgb = RGBColor(0x1F, 0x38, 0x64)
            elif level == 3:
                h = doc.add_heading(level=2)
                add_inline_markdown(h, text, base_size=14)
                for r in h.runs:
                    r.font.size = Pt(13)
                    r.font.color.rgb = RGBColor(0x2F, 0x54, 0x96)
            else:
                h = doc.add_heading(level=3)
                add_inline_markdown(h, text, base_size=12)
                for r in h.runs:
                    r.font.size = Pt(11.5)
            i += 1
            continue

        # tables
        if TABLE_ROW_RE.match(line):
            table_lines = []
            j = i
            while j < n and TABLE_ROW_RE.match(lines[j]):
                table_lines.append(lines[j])
                j += 1
            rows = []
            for k, tl in enumerate(table_lines):
                if k == 1 and TABLE_SEP_RE.match(tl):
                    continue
                rows.append(parse_table_row(tl))
            if rows:
                add_table(doc, rows)
                doc.add_paragraph()
            i = j
            continue

        # blockquote
        bq = BLOCKQUOTE_RE.match(line)
        if bq:
            buf = [bq.group(1)]
            j = i + 1
            while j < n and BLOCKQUOTE_RE.match(lines[j]):
                buf.append(BLOCKQUOTE_RE.match(lines[j]).group(1))
                j += 1
            text = ' '.join(x for x in buf if x is not None)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.4)
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            pPr = p._p.get_or_add_pPr()
            pBdr = OxmlElement('w:pBdr')
            left = OxmlElement('w:left')
            left.set(qn('w:val'), 'single')
            left.set(qn('w:sz'), '18')
            left.set(qn('w:space'), '8')
            left.set(qn('w:color'), '2F5496')
            pBdr.append(left)
            pPr.append(pBdr)
            add_inline_markdown(p, text, base_size=11)
            for r in p.runs:
                r.font.italic = True
            i = j
            continue

        # bullet list
        bm = BULLET_RE.match(line)
        if bm:
            indent = len(bm.group(1))
            p = doc.add_paragraph(style='List Bullet')
            p.paragraph_format.left_indent = Inches(0.25 + 0.25 * (indent // 2))
            add_inline_markdown(p, bm.group(2))
            i += 1
            continue

        # numbered list
        nm = NUM_RE.match(line)
        if nm:
            p = doc.add_paragraph(style='List Number')
            add_inline_markdown(p, nm.group(2))
            i += 1
            continue

        # regular paragraph (may wrap multiple source lines until blank)
        buf = [line]
        j = i + 1
        while j < n and lines[j].strip() != '' and not HEADING_RE.match(lines[j]) \
                and not TABLE_ROW_RE.match(lines[j]) and lines[j].strip() != '---' \
                and not lines[j].strip().startswith('```') \
                and not lines[j].strip().startswith('\\[') \
                and not lines[j].strip().startswith('\\begin{equation}') \
                and not BULLET_RE.match(lines[j]) and not NUM_RE.match(lines[j]) \
                and not BLOCKQUOTE_RE.match(lines[j]):
            buf.append(lines[j])
            j += 1
        text = ' '.join(x.strip() for x in buf)
        p = doc.add_paragraph()
        p.paragraph_format.space_after = Pt(8)
        add_inline_markdown(p, text)
        i = j

    doc.save(OUT)
    print('Saved:', OUT)


if __name__ == '__main__':
    main()
