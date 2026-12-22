"""Create test_table.pdf: two pages of text and a ruled table of FICTIONAL data.

The station names and numbers are invented on purpose: the model can't
know them from training, so a correct answer must come from the document.
Run: python make_test_pdf.py
"""
from fpdf import FPDF

INTRO = (
    "This report summarises twelve coastal light stations managed by the "
    "Northern Coast Lights Board. Each station is listed with the year it "
    "first showed a light, the height of the light above sea level in metres, "
    "its nominal range in nautical miles, its light pattern, and the year the "
    "station was automated and its keepers withdrawn. Range depends on both the "
    "height of the light and the power of the lamp, so a taller tower does not "
    "always see farther. All figures come from the Board's 2024 survey."
)

HEADER = ["Station", "Opened", "Height (m)", "Range (nmi)", "Light pattern", "Automated"]
ROWS = [
    ["Avalon Point", "1851", "28", "18", "Fl W 5s", "1979"],
    ["Briar Head", "1859", "35", "21", "Fl(2) W 10s", "1983"],
    ["Cobble Rock", "1864", "22", "14", "Oc R 6s", "1968"],
    ["Dunmore Spit", "1870", "41", "24", "Fl(3) W 15s", "1991"],
    ["Eastwick Ness", "1873", "19", "12", "Iso W 4s", "1972"],
    ["Fallow Bank", "1878", "31", "19", "Fl W 3s", "1985"],
    ["Grey Mare Rock", "1882", "46", "25", "Fl(2) R 12s", "1998"],
    ["Hollin Sound", "1887", "26", "16", "Oc W 8s", "1976"],
    ["Ivy Bar", "1891", "17", "10", "Q W", "1966"],
    ["Juniper Ledge", "1896", "38", "22", "Fl(4) W 20s", "1994"],
    ["Kestrel Isle", "1902", "33", "20", "LFl W 10s", "1988"],
    ["Lantern Cove", "1909", "24", "15", "Fl G 5s", "1981"],
]

NOTES = (
    "Notes on the survey. Grey Mare Rock was the last station on this coast to "
    "lose its resident keepers. Ivy Bar uses a quick-flashing light because it "
    "marks a narrow channel entrance where ships need to find it fast. Stations "
    "with red or green lights mark the sides of channels rather than headlands."
)

pdf = FPDF()
pdf.set_font("Helvetica", size=11)

pdf.add_page()
pdf.set_font("Helvetica", style="B", size=16)
pdf.cell(0, 10, "Coastal Light Stations: 2024 Survey", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", size=11)
pdf.multi_cell(0, 6, INTRO)
pdf.ln(4)
pdf.set_font("Helvetica", style="B", size=11)
pdf.cell(0, 8, "Table 1: Light stations surveyed in 2024", new_x="LMARGIN", new_y="NEXT")
pdf.set_font("Helvetica", size=11)
with pdf.table(col_widths=(34, 18, 20, 20, 28, 20)) as table:  # draws ruled borders
    for row in [HEADER] + ROWS:
        r = table.row()
        for cell in row:
            r.cell(cell)

pdf.add_page()
pdf.multi_cell(0, 6, NOTES)

pdf.output("test_table.pdf")
print("Wrote test_table.pdf")
