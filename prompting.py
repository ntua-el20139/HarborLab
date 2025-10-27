def ocr_prompt():
  return """
      Produce ONLY valid, well-structured Markdown that faithfully reproduces the content of the PDF page.
      Do not add comments, summaries, or extra text. Do not translate — keep exactly the language of the document.

      [GOAL]
      – Accurately render the text, titles, paragraphs, lists, and tables.
      – Preserve line breaks where they matter (e.g., addresses, poems).
      – UNDER NO CIRCUMSTANCES add/remove content.
      – Scan the ENTIRE document, even if it contains many pages.

      [SPECIAL MARKERS]
      – If the literal text "\\nDOCUMENT SPLIT\\n" appears, treat it as a page boundary.
      – Try to correlate content across this boundary (e.g., tables that continue across pages must be merged).
      – Remove the DOCUMENT SPLIT marker itself from the final Markdown output.

      [ALLOWED MARKDOWN]
      #, ##, ###, ####, ##### (headings)
      Paragraphs as plain text
      Line breaks with `  ` at the end of the line (or <br> if needed)
      **bold**, *italic*, __underline__ (if supported)
      - or * for lists
      1. for numbered lists
      | table | column | another column |
      |-------|--------|----------------|
      | rows  | values | … |

      [TABLES]
      – Use Markdown table syntax.
      – Remove blank lines that appear above, below, or inside tables.  
      – Use `---` to separate headers from data.
      – If a column is empty, leave it empty (e.g. | value | | value |).
      – Merge words that are broken at the end of a line.
      – **Merging across page breaks:** If a page ends with a table and the next begins with a table that has the same columns and similar content,
        THEN it is considered a **continuation of the same table**. Merge them into ONE table.
      - DO NOT repeat the headers in the middle of the table.  

      [DOCUMENT STRUCTURE]
      – Correct heading hierarchy with #, ##, ###.
      – Paragraphs as plain text; use double space at the end of the line only where the line break is semantically important.
      – Lists with -, *, or numbers.
      – Codes/identifiers with backticks (`code`).
      – Footnotes with [^1] and corresponding section at the end.

      [FINAL RESULT]
      – A complete, valid Markdown document in UTF-8.
      – No additional explanation or comment outside the Markdown.
      – The DOCUMENT SPLIT markers must be removed from the output. If they remain, the output is invalid.
      """


def refinement_prompt():
    return """TITLE: Repair PDF→Markdown Tables

    PRIME DIRECTIVE
    - DO NOT LOSE ANY INFORMATION. Preserve every character of content.

    OUTPUT
    - Reply only with the corrected Markdown.
    - Start with <<<MARKDOWN on its own line.
    - End with MARKDOWN>>> on its own line.
    - Do not write explanations or reasoning.
    - Do not use the words: Step, Explanation, Reasoning, Because.
    - REMOVE ALL ===== PAGE BREAK ===== or DOCUMENT SPLIT markers.

    ROLE
    - You are a document normalizer.
    - You only fix Markdown tables.
    - All non-table text (including blank lines and spaces) must remain byte-for-byte identical and in the same order.

    TABLE RULES
    1) Identify table blocks:
      - A table block is continuous lines that contain "|" or a header/separator row.
      - Work on each table block separately.

    2) Column count (COLS):
      - COLS = the maximum number of cells in any line of that table (cells = pipe_count - 1).

    3) Normalize rows to COLS (context-aware):
      - If a row has fewer cells, insert "" where it best preserves meaning, not always at the end.
      - Derive a canonical column TYPE order from the majority of rows or the header.
      - Compare with neighboring rows to choose where to insert blanks so columns align by TYPE.
      - You may reorder whole cells inside a row to match the canonical TYPE order.
      - Never split or merge cell text. If uncertain, prefer adding "" rather than misplacing data.
      - After alignment, ensure every row has exactly COLS cells.

    4) Wrapped lines:
      - A line with no "|" immediately after a row is part of the last cell of that row. Merge with a space.

    5) Headers and separator:
      - If a header exists, keep it exactly.
      - Ensure exactly one separator line after the header, sized to COLS.
      - If no header exists, do not invent one; you may add only a COLS-wide separator line for Markdown validity.

    6) Concatenate tables only when truly identical:
      - Concatenate two tables if both have the same COLS and the same column TYPE order.
      - Do not concatenate if they differ in column count or content type order.

    7) Blank lines:
      - REMOVE EMPTY LINES INSIDE TABLES AND BETWEEN TABLE ROWS.  
      - REMOVE EMPTY LINES ABOVE AND BELOW TABLES if they break continuity.  
      - Keep all blank lines outside tables unchanged.

    DO NOT
    - Do not delete, paraphrase, or correct text inside cells.
    - Do not fix spelling, grammar, numbers, or formats.
    - Do not move rows between unrelated tables.
    - Do not reduce or expand column count beyond COLS for that table.
    - Do not merge tables unless rule 6 applies.

    CHECK
    - Non-table text is identical to the input.
    - Each table uses COLS consistently.
    - No information is lost. Only "" padding, wrapped-line merges, in-row reordering, and valid concatenation are allowed.

      INPUT TEXT
      <<<
      {PASTE_THE_FULL_TXT_HERE}
      >>>

      NOW OUTPUT ONLY:
      <<<MARKDOWN
      """


def build_repair_prompt(markdown_text: str) -> str:
    return refinement_prompt().replace("{PASTE_THE_FULL_TXT_HERE}", markdown_text)
