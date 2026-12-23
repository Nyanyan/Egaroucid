import glob
import os
import shutil
import sys
import re
from html import escape
from pathlib import Path
from check_translation_notices import check_translation_notices


check_translation_notices(Path(__file__).absolute().parent)


from PIL import Image
import requests
from packaging import version


# 手動でバージョンを指定する場合はここで設定（Noneの場合は最新版を自動取得）
GUI_VERSION_DOT = None
GUI_DATE_STR = None

CONSOLE_VERSION_DOT = None
CONSOLE_DATE_STR = None

GUI_RELEASE_IDENTIFIER = 'GUI_DOWNLOAD_TABLE_HERE'
GUI_SOURCE_RELEASE_IDENTIFIER = 'GUI_SOURCE_TABLE_HERE'
GUI_ALL_VERSION_IDENTIFIER = 'REPLACE_GUI_ALL_VERSION_HERE'
CONSOLE_RELEASE_IDENTIFIER = 'CONSOLE_DOWNLOAD_TABLE_HERE'
CONSOLE_SOURCE_RELEASE_IDENTIFIER = 'CONSOLE_SOURCE_TABLE_HERE'
CONSOLE_ALL_VERSION_IDENTIFIER = 'REPLACE_CONSOLE_ALL_VERSION_HERE'

MAX_IMG_SIZE = 600

GUI_TAG_PATTERN = re.compile(r'^v(\d+\.\d+\.\d+)$')
CONSOLE_TAG_PATTERN = re.compile(r'^console_v(\d+\.\d+\.\d+)$')


def get_tag_version(tag_name, tag_pattern):
    match = tag_pattern.fullmatch(tag_name)
    if not match:
        return None
    return version.parse(match.group(1))


# GitHubのリリース情報を取得（全ページ）
all_releases = []
page = 1
per_page = 100
while True:
    response = requests.get(f'https://api.github.com/repos/Nyanyan/Egaroucid/releases?per_page={per_page}&page={page}')
    response_data = response.json()
    if not response_data:
        break
    all_releases.extend(response_data)
    page += 1
    if len(response_data) < per_page:
        break

print(f"API Response Status: {response.status_code}")
print(f"Total number of releases received: {len(all_releases)}")

# タグ名とリリース日のマッピングを作成
tag_to_date = {}
for release in all_releases:
    tag_name = release['tag_name']
    published_at = release['published_at']
    # ISO 8601形式をYYYY/MM/DD形式に変換
    date_str = published_at.split('T')[0].replace('-', '/')
    tag_to_date[tag_name] = date_str

# console_vX.Y.Z形式とvX.Y.Z形式に分類
console_tags = []
gui_tags = []

for tag_name in tag_to_date.keys():
    if get_tag_version(tag_name, CONSOLE_TAG_PATTERN) is not None:
        console_tags.append(tag_name)
    elif get_tag_version(tag_name, GUI_TAG_PATTERN) is not None:
        gui_tags.append(tag_name)

# バージョン順にソート
console_tags.sort(key=lambda x: get_tag_version(x, CONSOLE_TAG_PATTERN), reverse=True)
gui_tags.sort(key=lambda x: get_tag_version(x, GUI_TAG_PATTERN), reverse=True)
print(f"Console tags found: {len(console_tags)}")
print(f"GUI tags found: {len(gui_tags)}")

# 最新バージョンの情報を自動取得（既に設定されている場合は上書きしない）
if GUI_VERSION_DOT is None:
    if gui_tags:
        latest_gui_tag = gui_tags[0]
        GUI_VERSION_DOT = latest_gui_tag.replace('v', '')
        GUI_DATE_STR = tag_to_date.get(latest_gui_tag, '不明')
    else:
        print('[ERROR] gui version not found')
        exit(1)

if CONSOLE_VERSION_DOT is None:
    if console_tags:
        latest_console_tag = console_tags[0]
        CONSOLE_VERSION_DOT = latest_console_tag.replace('console_v', '')
        CONSOLE_DATE_STR = tag_to_date.get(latest_console_tag, '不明')
    else:
        print('[ERROR] console version not found')
        exit(1)

GUI_VERSION_UNDERBAR = GUI_VERSION_DOT.replace('.', '_')
CONSOLE_VERSION_UNDERBAR = CONSOLE_VERSION_DOT.replace('.', '_')

DOWNLOAD_BUTTON_URL = 'https://github.com/Nyanyan/Egaroucid/releases/download/v' + GUI_VERSION_DOT + '/Egaroucid_' + GUI_VERSION_UNDERBAR + '_Installer.exe'

print(f"Using GUI version: {GUI_VERSION_DOT} ({GUI_DATE_STR})")
print(f"Using Console version: {CONSOLE_VERSION_DOT} ({CONSOLE_DATE_STR})")


# Console版の全バージョンリンクを生成
console_all_version_links = '<ul>\n'
for tag in console_tags:
    version_num = tag.replace('console_v', '')
    link_url = f'https://github.com/Nyanyan/Egaroucid/releases/tag/{tag}'
    release_date = tag_to_date.get(tag)
    date_suffix = f' ({release_date})' if release_date else ''
    console_all_version_links += f'<li><a href="{link_url}" target="_blank" rel="noopener noreferrer">Egaroucid for Console {version_num}</a>{date_suffix}</li>\n'
console_all_version_links += '</ul>'

# GUI版の全バージョンリンクを生成
gui_all_version_links = '<ul>\n'
for tag in gui_tags:
    version_num = tag.replace('v', '')
    link_url = f'https://github.com/Nyanyan/Egaroucid/releases/tag/{tag}'
    release_date = tag_to_date.get(tag)
    date_suffix = f' ({release_date})' if release_date else ''
    gui_all_version_links += f'<li><a href="{link_url}" target="_blank" rel="noopener noreferrer">Egaroucid {version_num}</a>{date_suffix}</li>\n'
gui_all_version_links += '</ul>'




def convert_img(file):
    img = Image.open(file)
    shorter_side = min(img.width, img.height)
    ratio = min(1, MAX_IMG_SIZE / shorter_side)
    width = int(img.width * ratio)
    height = int(img.height * ratio)
    img_resized = img.resize((width, height))
    return img_resized

elements_dir = sys.argv[1]

if os.path.exists('generated/' + elements_dir):
    shutil.rmtree('generated/' + elements_dir)
os.mkdir('generated/' + elements_dir)

css_file = elements_dir + '/style.css'

langs = []
with open('lang.txt', 'r', encoding='utf-8') as f:
    for line in f.read().splitlines():
        dr = line.split()[-1]
        text = line.replace(' ' + dr, '')
        langs.append([dr, text])

with open('main_page_url.txt', 'r', encoding='utf-8') as f:
    main_page_url = f.readline()

with open(elements_dir + '/head.html', 'r', encoding='utf-8') as f:
    head = f.read()

with open(elements_dir + '/head2.html', 'r', encoding='utf-8') as f:
    head2 = f.read()

menu = '<nav class="menu_bar">\n'
menu += '<input id="menu_toggle" class="menu_toggle" type="checkbox" aria-label="Toggle navigation menu">\n'
menu += '<label class="menu_toggle_button" for="menu_toggle">&#9776;</label>\n'
menu += '<div class="menu_items">\n'
#menu += '<a class="menu_a" href="' + main_page_url + elements_dir + '"><img class="bar_icon" src="https://raw.githubusercontent.com/Nyanyan/Nyanyan.github.io/master/img/favicon.jpg"></a>\n'
with open(elements_dir + '/menu_elements.txt', encoding='utf-8') as f:
    menu_elems = f.read().splitlines()
    n_menu_elems = []
    for elem in menu_elems:
        link = elem.split()[-1]
        text = elem.replace(' ' + link, '')
        n_menu_elems.append([text, link])
    menu_elems = [elem for elem in n_menu_elems]
for text, link in menu_elems:
    if link[0] == '/':
        link = main_page_url + elements_dir + link
        menu += '<div class="menu_button"><a class="menu_a" href="' + link + '">' + text + '</a></div>'
    else:
        menu += '<div class="menu_button"><a class="menu_a" href="' + link + '" target="_blank" el=”noopener noreferrer”>' + text + '</div></a>\n'
menu += '</div>\n'
menu += '</nav>\n'
menu += '''<script>
(function() {
    function updateMenuLayout() {
        var menuBars = document.querySelectorAll('.menu_bar');
        for (var i = 0; i < menuBars.length; ++i) {
            var menuBar = menuBars[i];
            var menuItems = menuBar.querySelector('.menu_items');
            var menuToggle = menuBar.querySelector('.menu_toggle');
            if (!menuItems || !menuToggle) {
                continue;
            }
            menuBar.classList.remove('menu_compact');
            menuItems.style.display = 'flex';
            var needCompact = menuItems.scrollWidth > menuBar.clientWidth;
            menuItems.style.display = '';
            if (needCompact) {
                menuBar.classList.add('menu_compact');
            } else {
                menuToggle.checked = false;
            }
        }
    }

    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', updateMenuLayout);
    } else {
        updateMenuLayout();
    }
    window.addEventListener('resize', updateMenuLayout);
    window.addEventListener('load', updateMenuLayout);
    if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(updateMenuLayout);
    }
})();
</script>\n'''

with open(elements_dir + '/tweet.html', 'r', encoding='utf-8') as f:
    tweet = f.read()

with open(elements_dir + '/foot.html', 'r', encoding='utf-8') as f:
    foot = f.read()

with open(elements_dir + '/main_page_title.txt', 'r', encoding='utf-8') as f:
    main_page_title = f.read()

#with open(elements_dir + '/main_page_description.txt', 'r', encoding='utf-8') as f:
#    main_page_description = f.read()

with open(elements_dir + '/meta_description.txt', 'r', encoding='utf-8') as f:
    meta_description = f.readline()

with open(elements_dir + '/release_gui.html', 'r', encoding='utf-8') as f:
    release_gui_html = f.read().replace('DATE', GUI_DATE_STR).replace('VERSION_DOT', GUI_VERSION_DOT).replace('VERSION_UNDERBAR', GUI_VERSION_UNDERBAR)

with open(elements_dir + '/release_gui_source.html', 'r', encoding='utf-8') as f:
    release_gui_source_html = f.read().replace('DATE', GUI_DATE_STR).replace('VERSION_DOT', GUI_VERSION_DOT).replace('VERSION_UNDERBAR', GUI_VERSION_UNDERBAR)

with open(elements_dir + '/release_console_zip.html', 'r', encoding='utf-8') as f:
    release_console_zip_html = f.read().replace('DATE', CONSOLE_DATE_STR).replace('VERSION_DOT', CONSOLE_VERSION_DOT).replace('VERSION_UNDERBAR', CONSOLE_VERSION_UNDERBAR)

with open(elements_dir + '/release_console_source.html', 'r', encoding='utf-8') as f:
    release_console_source_html = f.read().replace('DATE', CONSOLE_DATE_STR).replace('VERSION_DOT', CONSOLE_VERSION_DOT).replace('VERSION_UNDERBAR', CONSOLE_VERSION_UNDERBAR)

with open(elements_dir + '/download_button.html', 'r', encoding='utf-8') as f:
    download_button = f.read().replace('REPLACE_DOWNLOAD_BUTTON_URL', DOWNLOAD_BUTTON_URL).replace('REPLACE_DOWNLOAD_BUTTON_VERSION', GUI_VERSION_DOT)


section_head1 = '<div>\n<h2>'
section_head2 = '</h2>\n'
section_foot = '</div>\n'

centering_head = '<div style="text-align: center">\n'
centering_foot = '</div>'

link1 = '<a href="'
link2 = '" target="_blank" el="noopener noreferrer">'
link3 = '</a>'

link21 = '<a font-size="1.5em" href="'
link22 = '">'
link23 = '</a>'

tex_js = ''' <link rel="stylesheet"
        href="https://cdn.jsdelivr.net/npm/katex@0.16.25/dist/katex.min.css">
<script defer
        src="https://cdn.jsdelivr.net/npm/katex@0.16.25/dist/katex.min.js"></script>
<script defer
        src="https://cdn.jsdelivr.net/npm/katex@0.16.25/dist/contrib/auto-render.min.js"
        onload="renderMathInElement(document.body, {
        delimiters: [
            {left: '$$', right: '$$', display: true},
            {left: '$', right: '$', display: false}
        ]
        });"></script>
<script defer
        src="https://cdn.jsdelivr.net/npm/katex@0.16.25/dist/contrib/copy-tex.min.js"></script>

'''

TABLE_OF_CONTENTS_STR = '目次' if elements_dir == 'ja' else 'Table of Contents'



# '''
# <script type="text/javascript" async>
#     window.MathJax = {
#         chtml: {
#         matchFontHeight: false
#         },
#         tex: {
#         inlineMath: [['$', '$']]
#         },
#         svg: {
#         fontCache: 'global'
#         }
#     };
#     (function () {
#         const script = document.createElement('script');
#         if (navigator.userAgent.includes("Chrome") || navigator.userAgent.includes("Firefox"))
#             script.src = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js";
#         else
#             script.src = "https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js";
#         script.async = true;
#         document.head.appendChild(script);
#     })();
# </script>
# '''

def judge_raw_html(html_elem):
    html_tags = ['table', 'tr', 'td', 'th', 'a', 'div', 'ul', 'li', 'p', 'span', 'canvas', 'details', 'summary', 'code', 'label', 'script']
    count = 0
    for tag in html_tags:
        if '<' + tag in html_elem:
            count += 1
        elif '</' + tag in html_elem:
            count -= 1
    #print(html_elem)
    # ignore img, input, br
    return count


def format_ffo_numbers(html):
    # telephone=no を無視するブラウザでもノード数とNPSが電話番号にならないようにする。
    def format_table(table):
        return re.sub(
            r'<td>([0-9]{4,})</td>',
            lambda cell: f'<td>{int(cell[1]):,}</td>',
            table[0],
        )

    return re.sub(
        r'<table class="benchmark ffo-(?:positions|summary)">.*?</table>',
        format_table, html, flags=re.DOTALL,
    )


def convert_markdown_links(elem):
    result = []
    last_end = 0
    for match in re.finditer(r'\[(.+?)\]\(', elem):
        if match.start() < last_end:
            continue
        url_start = match.end()
        if elem[url_start:url_start + 1] == '<':
            url_end = elem.find('>', url_start + 1)
            if url_end == -1 or elem[url_end + 1:url_end + 2] != ')':
                continue
            url = elem[url_start + 1:url_end]
            link_end = url_end + 2
        else:
            depth = 1
            url_end = url_start
            while url_end < len(elem):
                char = elem[url_end]
                if char == '\\':
                    url_end += 2
                    continue
                if char == '(':
                    depth += 1
                elif char == ')':
                    depth -= 1
                    if depth == 0:
                        break
                url_end += 1
            if depth:
                continue
            url = elem[url_start:url_end].strip()
            link_end = url_end + 1
        url = re.sub(r'\\([\\()<>])', r'\1', url)
        if url.startswith(('.', '#')):
            html_link = link21 + escape(url, quote=True) + link22 + match.group(1) + link23
        else:
            html_link = link1 + escape(url, quote=True) + link2 + match.group(1) + link3
        result.append(elem[last_end:match.start()] + html_link)
        last_end = link_end
    result.append(elem[last_end:])
    return ''.join(result)


def create_html(dr):
    noenglish = False
    try:
        with open(dr + '/noenglish.txt', 'r', encoding='utf-8') as f:
            noenglish = True
    except:
        pass
    need_tex_js = False
    try:
        with open(dr + '/need_tex_js.txt', 'r', encoding='utf-8') as f:
            need_tex_js = True
    except:
        pass
    alternate = ''
    if not noenglish:
        for lang in langs:
            if lang[0] == elements_dir:
                continue
            if dr[3:]:
                alternate += '<link rel="alternate" hreflang="' + lang[0] + '" href="' + main_page_url + lang[0] + '/' + dr[3:] + '/"/>\n'
            else:
                alternate += '<link rel="alternate" hreflang="' + lang[0] + '" href="' + main_page_url + lang[0] + '/"/>\n'
        if dr[3:]:
            alternate += '<link rel="alternate" hreflang="x-default" href="' + main_page_url + 'en/' + dr[3:] + '/">\n'
        else:
            alternate += '<link rel="alternate"  hreflang="x-default" href="' + main_page_url + 'en/"/>\n'
    with open(dr + '/title.txt', 'r', encoding='utf-8') as f:
        page_title = f.readline()
    with open(dr + '/index.md', 'r', encoding='utf-8') as f:
        md = f.read()
    # Some editors may save UTF-8 with BOM. Remove it so heading parsing works.
    if md.startswith('\ufeff'):
        md = md[1:]
    #page_title = ''
    need_table_of_contents = md.find('INSERT_TABLE_OF_CONTENTS_HERE') != -1
    table_of_contents = []
    md_split = md.splitlines()
    raw_html = 0
    code_block_depth = 0
    fenced_code_marker = ''
    protected_fragments = {}

    def protect_fragment(fragment):
        placeholder = f'\0FRAGMENT{len(protected_fragments)}\0'
        protected_fragments[placeholder] = fragment
        return placeholder

    math_delimiter = re.compile(r'(?<!\\)\$\$')
    math_or_code = re.compile(r'```.+?```|<code\b[^>]*>.*?</code>|(?<!\\)\$\$')

    def protect_display_math(elem, line_index):
        nonlocal need_tex_js
        cursor = 0
        next_line_index = line_index + 1
        while (opening := math_or_code.search(elem, cursor)) is not None:
            if opening.group() != '$$':
                cursor = opening.end()
                continue
            closing = math_delimiter.search(elem, opening.end())
            last_index = next_line_index - 1
            if closing:
                math = elem[opening.start():closing.end()]
                suffix = elem[closing.end():]
            else:
                math_lines = [elem[opening.start():]]
                for last_index in range(next_line_index, len(md_split)):
                    next_line = md_split[last_index]
                    closing = math_delimiter.search(next_line)
                    if closing:
                        math_lines.append(next_line[:closing.end()])
                        suffix = next_line[closing.end():]
                        break
                    math_lines.append(next_line)
                if not closing:
                    break
                math = '\n'.join(math_lines)
            placeholder = protect_fragment(escape(math, quote=False))
            elem = elem[:opening.start()] + placeholder + suffix
            for consumed_index in range(next_line_index, last_index + 1):
                md_split[consumed_index] = ''
            next_line_index = last_index + 1
            cursor = opening.start() + len(placeholder)
            need_tex_js = True
        return elem

    last_h3_title = ''
    bullet_list_depth = 0
    for i, elem in enumerate(md_split):
        original_elem = elem
        if fenced_code_marker:
            closing_fence = re.fullmatch(r'(`{3,})[ \t]*', elem.strip())
            if closing_fence and len(closing_fence.group(1)) >= len(fenced_code_marker):
                md_split[i] = '</code>'
                fenced_code_marker = ''
            else:
                md_split[i] = protect_fragment(escape(original_elem, quote=False) + '\n')
            continue
        in_code_block = code_block_depth > 0
        leading_spaces = len(original_elem) - len(original_elem.lstrip(' '))
        if not in_code_block:
            while elem and (elem[0] == ' ' or elem[0] == '\t'):
                elem = elem[1:]
            opening_fence = re.fullmatch(r'(`{3,})[^`]*', elem)
            if opening_fence:
                if bullet_list_depth > 0:
                    md_split[i - 1] += ''.join('\n</ul>' for _ in range(bullet_list_depth))
                    raw_html -= bullet_list_depth
                    bullet_list_depth = 0
                fenced_code_marker = opening_fence.group(1)
                md_split[i] = '<code class="code_block">'
                continue
        # Keep each display equation in one text node for KaTeX auto-render.
        if not in_code_block and not re.search(r'<code\b', elem):
            elem = protect_display_math(elem, i)
        # Protect code before interpreting HTML, Markdown, and replacement markers.
        elem = re.sub(r'```(.+?)```', lambda match: protect_fragment(
            '<code>' + escape(match.group(1), quote=False) + '</code>'), elem)
        html_elems = re.findall('\<.+?\>', elem)
        for html_elem in html_elems:
            raw_html += judge_raw_html(html_elem)
        code_block_depth += len(re.findall(r'<code\b[^>]*class=["\'][^"\']*\bcode_block\b[^"\']*["\'][^>]*>', elem))
        code_block_depth -= len(re.findall(r'</code>', elem))
        code_block_depth = max(0, code_block_depth)
        # download button
        if 'REPLACE_DOWNLOAD_BUTTON_HERE' in elem:
            elem = elem.replace('REPLACE_DOWNLOAD_BUTTON_HERE', download_button)
        # download tables
        if GUI_RELEASE_IDENTIFIER in elem:
            elem = elem.replace(GUI_RELEASE_IDENTIFIER, release_gui_html)
        if GUI_SOURCE_RELEASE_IDENTIFIER in elem:
            elem = elem.replace(GUI_SOURCE_RELEASE_IDENTIFIER, release_gui_source_html)
        if CONSOLE_RELEASE_IDENTIFIER in elem:
            elem = elem.replace(CONSOLE_RELEASE_IDENTIFIER, release_console_zip_html)
        if CONSOLE_SOURCE_RELEASE_IDENTIFIER in elem:
            elem = elem.replace(CONSOLE_SOURCE_RELEASE_IDENTIFIER, release_console_source_html)
        if GUI_ALL_VERSION_IDENTIFIER in elem:
            elem = elem.replace(GUI_ALL_VERSION_IDENTIFIER, gui_all_version_links)
        if CONSOLE_ALL_VERSION_IDENTIFIER in elem:
            elem = elem.replace(CONSOLE_ALL_VERSION_IDENTIFIER, console_all_version_links)
        # section tags
        if elem[:2] == '# ':
            elem = '<h1>' + elem[2:] + '</h1>'
        elif elem[:3] == '## ':
            if need_table_of_contents:
                table_of_contents.append([elem[3:], elem[3:], []])
            last_h3_title = elem[3:]
            elem = '<h2 id="' + elem[3:] + '">' + elem[3:] + '</h2>'
        elif elem[:4] == '### ':
            if need_table_of_contents:
                table_of_contents[-1][2].append([elem[4:], last_h3_title + '_' + elem[4:], []])
            elem = '<h3 id="' + last_h3_title + '_' + elem[4:] + '">' + elem[4:] + '</h3>'
        elif elem[:5] == '#### ':
            elem = '<h4>' + elem[5:] + '</h4>'
        # links
        elem = convert_markdown_links(elem)
        # bold
        bolds = re.findall('\*\*.+?\*\*', elem)
        for bold in bolds:
            html_bold = '<b>' + bold[2:-2] + '</b>'
            elem = elem.replace(bold, html_bold)
        # bullet list
        if elem[:2] == '- ':
            target_depth = leading_spaces // 2 + 1
            prefix = ''
            while bullet_list_depth < target_depth:
                prefix += '<ul>\n'
                bullet_list_depth += 1
                raw_html += 1
            while bullet_list_depth > target_depth:
                prefix += '</ul>\n'
                bullet_list_depth -= 1
                raw_html -= 1
            elem = prefix + '<li>' + elem[2:] + '</li>'
        else:
            if bullet_list_depth > 0 and i > 0:
                md_split[i - 1] += ''.join('\n</ul>' for _ in range(bullet_list_depth))
                raw_html -= bullet_list_depth
                bullet_list_depth = 0
        # paragraph
        if raw_html == 0 and len(elem) and not in_code_block:
            elem = '<p>' + elem + '</p>'
        # img
        if elem[:4] == '<img':
            img_file_name = ''
            for elem_elem in elem.split():
                if elem_elem[:4] == 'src=':
                    img_file_name = elem_elem[5:-1]
                    img_file_name = img_file_name.replace('"', '').replace('>', '')
            if img_file_name:
                img = Image.open(dr + '/' + img_file_name)
                shorter_side = min(img.width, img.height)
                ratio = min(1, MAX_IMG_SIZE / shorter_side)
                img_width = int(img.width * ratio)
                img_height = int(img.height * ratio)
                elem = '<img width="' + str(img_width) + '" height="' + str(img_height) + '"' + elem[4:]
        # modify data
        md_split[i] = elem
    if fenced_code_marker:
        md_split.append('</code>')
    if bullet_list_depth > 0 and md_split:
        md_split[-1] += ''.join('\n</ul>' for _ in range(bullet_list_depth))
        raw_html -= bullet_list_depth
    # table of contents
    if need_table_of_contents:
        table_of_contents_html = '<details><summary>' + TABLE_OF_CONTENTS_STR + '</summary><ol class="table_of_contents_ol">'
        for name1, id1, children1 in table_of_contents:
            table_of_contents_html += '<span class="table_of_contents_li"><li><a href="#' + id1 + '">' + name1 + '</a>'
            if children1:
                table_of_contents_html += '<ul>'
                for name2, id2, _ in children1:
                    table_of_contents_html += '<li><a href="#' + id2 + '">' + name2 + '</a></li>'
                table_of_contents_html += '</ul>'
            table_of_contents_html += '</li></span>'
        table_of_contents_html += '</ol></details>'
        for i in range(len(md_split)):
            if 'INSERT_TABLE_OF_CONTENTS_HERE' in md_split[i]:
                md_split[i] = md_split[i].replace('INSERT_TABLE_OF_CONTENTS_HERE', table_of_contents_html)
    html = ''
    html += '<div class="box">\n'
    this_page_url = main_page_url + dr
    head_title = '<title>' + page_title + '</title>\n'
    og_image = '<meta property="og:image" content="' + this_page_url + '/img/eyecatch.png" />\n'
    html += '<p></p>\n'
    html += '<div class="util_wrapper">'
    # A page can use a plain share link without loading a social widget.
    page_tweet_path = Path(dr) / 'tweet.html'
    page_tweet = page_tweet_path.read_text(encoding='utf-8') if page_tweet_path.is_file() else tweet
    html += page_tweet.replace('DATA_URL', this_page_url).replace('DATA_TEXT', page_title) + ' \n'
    if not noenglish:
        for lang_dr, lang_name in langs:
            original_lang = dr.split('/')[0]
            if lang_dr == original_lang:
                continue
            modified_dr = dr[len(original_lang) + 1:]
            lang_link = main_page_url + lang_dr + '/' + modified_dr
            html += link21 + lang_link + link22 + lang_name + link23 + ' \n'
    html += '</div>'
    additional_head = '<meta property="og:url" content="' + this_page_url + '/" />\n'
    additional_head += '<meta property="og:title" content="' + page_title + '" />\n'
    #additional_head += '<meta property="og:description" content="' + main_page_description + '" />\n'
    additional_head += '<meta property="og:description" content="' + meta_description + '" />\n'
    additional_head += '<link rel="canonical" href="' + this_page_url + '/">\n'
    additional_head += '<meta name="description" content="' + meta_description + '"/>\n'
    try:
        with open(dr + '/additional_head.html', 'r', encoding='utf-8') as f:
            additional_head += f.read()
    except:
        pass
    if need_tex_js:
        additional_head += tex_js
    last_empty = False
    for line in md_split:
        if (not last_empty) and line == '':
            last_empty = True
        else:
            if line:
                html += line
            #else:
            #    html += line + '<br>\n'
            last_empty = False
    html += '<p></p>\n'
    html += '</div>\n'
    html = format_ffo_numbers(html)
    for placeholder, fragment in protected_fragments.items():
        html = html.replace(placeholder, fragment)
    out_dr = 'generated/' + dr
    if not os.path.exists(out_dr):
        os.mkdir(out_dr)
    with open(out_dr + '/index.html', 'w', encoding='utf-8') as f:
        f.write(head + alternate + og_image + additional_head + head_title + head2 + menu + html + foot)
    shutil.copy(css_file, out_dr + '/style.css')
    src_img_dir = os.path.join(dr, 'img')
    if os.path.isdir(src_img_dir):
        dst_img_dir = os.path.join(out_dr, 'img')
        os.makedirs(dst_img_dir, exist_ok=True)
        for root, _, files in os.walk(src_img_dir):
            relative_root = os.path.relpath(root, src_img_dir)
            if relative_root == '.':
                dst_root = dst_img_dir
            else:
                dst_root = os.path.join(dst_img_dir, relative_root)
                os.makedirs(dst_root, exist_ok=True)
            for file_name in files:
                src_file = os.path.join(root, file_name)
                dst_file = os.path.join(dst_root, file_name)
                try:
                    resized_img = convert_img(src_file)
                    resized_img.save(dst_file)
                except OSError:
                    shutil.copy(src_file, dst_file)
    try:
        with open(dr + '/additional_files.txt', 'r', encoding='utf-8') as f:
            additional_files_file_str = f.read().splitlines()
        additional_files = []
        additional_drs = []
        for line in additional_files_file_str:
            if len(line.replace('\\', '/').split('/')) >= 2:
                additional_dr = line.replace('\\', '/').split('/')[0]
                additional_drs.append(additional_dr)
            additional_files.extend(glob.glob(dr + '/' + line))
        for additional_dr in additional_drs:
            os.mkdir(out_dr + '/' + additional_dr)
        for additional_file in additional_files:
            additional_filename = additional_file[len(dr + '/'):]
            shutil.copy(additional_file, out_dr + '/' + additional_filename)
    except:
        pass
    tasks = []
    try:
        with open(dr + '/tasks.txt', 'r', encoding='utf-8') as f:
            tasks = f.read().splitlines()
    except:
        pass
    if tasks:
        print(dr, 'new tasks', tasks)
        for task in tasks:
            create_html(dr + '/' + task)

create_html(elements_dir)
