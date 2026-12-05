import sys

sys.path.insert(0, "scripts")
from realbraille_angelina import layout  # noqa: E402
from realbraille_nls import brf_paragraphs, html_paragraphs  # noqa: E402


def test_brf_paragraphs():
    brf = ("        ,HEAD+\n"
           "  ,! F/ P>A\n"
           "\x0cGRAPH\n"
           "CONT9UES HERE                         #C\n"
           "\n"
           '  ,CONT5TS """""" #A\n'
           "  ,SECOND4\n")
    assert brf_paragraphs(brf) == [",HEAD+", ",! F/ P>A GRAPH CONT9UES HERE", ",SECOND4"]


def test_html_paragraphs():
    h = "<style>x</style><h3 id=a>Title &amp; more</h3><p class=q>One <a href=#>two</a>\n three.</p>"
    assert html_paragraphs(h) == ["Title & more", "One two three."]


def test_layout_lines_and_spaces():
    rows = [(0.10, 0.1, 0.02, 0.03, 1), (0.13, 0.1, 0.02, 0.03, 3), (0.16, 0.1, 0.02, 0.03, 3),
            (0.25, 0.1, 0.02, 0.03, 9), (0.10, 0.3, 0.02, 0.03, 1)]
    text, n = layout(rows)
    assert n == 2 and text == "\u2801\u2803\u2803 \u2809 \u2801"
