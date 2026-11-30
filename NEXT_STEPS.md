# Next steps (updated 28 Nov 2026, evening, new MacBook). READ THIS FIRST.

Claude: hold Avish to docs/memory.md. Keep sessions lean (weekly usage is limited). Run tests with
`env -u PYTHONDONTWRITEBYTECODE python3 -m pytest ...` (this shell's PYTHONDONTWRITEBYTECODE=1 makes app.py reload
modules in every test process and causes false failures).

## Already pushed (28 Nov)
"the crash check", "site improvements in UI", "redesign commit for the plans we have made": the redesign, the Opus
review's 7 fixes. Live site: https://herding-crashes.streamlit.app (sleeps when idle; wake it a few minutes before a demo).

## Phase A (done, not committed): independent re-check, reports in testing_checks/
- a1_tail_range: proposal's 2.6-3 is fine; Gopikrishnan's S&P 500 gives 2.93 / 3.02; "herding strength" is the right term.
- a2_sweep: saved numbers reproduce exactly; fresh seeds (700000+) reproduce every measure; Black Monday wait very uncertain.
- a4_engine: no safe speed-up worth applying; engine unchanged.
- a6_data: data inventory, delete lists, stock set (REPORT.md saved by the main session).
- Opus review of all four: tail match is partly by design (fit targets: stats.FINGERPRINT); 2.5-3.5 was chosen after
  the results; app.py SITE_MODULES must drop politics/factors when they are deleted.

## Phase B
1. DONE (not committed): check 3 judged against the proposal's 2.6-3.0 (explore.PROPOSAL_TAIL, tail_check(close=...),
   tail_interval = S&P's own 95% range ~2.57-3.34) -> scoreboard "🟡 Close". Honesty lines with tests
   (tests/test_review_fixes.py): partly-fitted tail, Black Monday wait with its Poisson range (explore.wait_interval,
   common.wait_range), excess kurtosis without Black Monday 11.4. Quick suite 1,487 passed; stress test 0 failures.
2. DONE (not committed; an Opus agent): steps 3-6, in order, tests after each:
   3 remove outside news (factors.py, Fig 16-18, 4 data files; oil/gold/copper moved to data/commodities/);
   4 remove the party study (politics.py, Fig 12-15, the `party` parameter end to end, app.py SITE_MODULES);
   5 stocks -> MSFT, DIS, HD, NKE, HON (rule: beta 0.9-1.1, household name, 5 sectors; NO kurtosis filter), rerun Fig 8;
   6 delete data/vix_fear_index_daily.csv and data/us_recessions_monthly.csv; then docs.
   Gates passed: quick suite green after each step; stress test 0 failures after step 4 and at the end;
   web/numbers.json unchanged (rerun into scratch/removals/: checks, sweep, crashes and facts identical; the
   paper comparison differs only in the 15th-16th digit, from the statistics, not the model). Fig 8 regenerated
   (11 of 70 cells unusual) and its RESULTS.md/GALLERY.md text rewritten. Docs updated. Suggested commits, one per
   step (3 outside news, 4 party study, 5 stocks, 6 VIX/recessions, docs), messages in Avish's words.
3. TODO after that: web/page_sources.py: one line that the proposal planned Stooq, but Stooq now blocks programs, so
   Yahoo with an independent FRED cross-check replaced it; add Dewachter & Lyrio (technical trading rules, cited in the
   proposal). Avish's own reflection on this belongs in Avish's write-up/video in Avish's own words, not on the site.
4. DONE: Sources note (Stooq -> Yahoo + FRED, within 0.12%) and Dewachter & Lyrio. Final Opus review (testing_checks/
   review_b/): fixed its findings (like-for-like kurtosis via explore.kurtosis_without_worst and numbers.json
   checks.herding.kurtosis_wo_worst, only that field added; fit-target wording; tail_interval block 250; README).
   Full suite 1,351 passed before these fixes; quick suite green after; stress test 0 failures.
   OPEN, FOR AVISH (rule 2, guess first): seed 1025's "92.6-sd fall" is not a crash but an overshoot: 99% of traders
   turn trend chasers, the price goes 413 -> 74 -> 286 in two days (-82%, +285%). It is one of the two
   Black-Monday-sized falls behind check 4; seed 1004's -26% is a real crash. Not fixed; the engine is unchanged.
   Also: docs/redesign/more.js (mock-up data) is stale; rerun docs/redesign/make_more.py if the mock-up matters.
5. TODO: commits, one per step, messages in Avish's own words (rule 5; ask Avish). Then push.

## Open, for Avish
- Journal size: journal/1769bda2-....jsonl is 95 MiB, under GitHub's 100 MiB limit, and that session ended (28 Nov 08:46), so it no longer grows. Do NOT change the hook (.claude/hooks/save_journal.py is the course's own journal setup, which graders read) and do not resume session 1769bda2. If a log nears 100 MiB, ask the course staff.
- Motion and ⌘K search: held back by the Dec 1 rule.
- Before Dec 3 (rule 9): explain herding/model.py, stats.hill_alpha and every proposal check out loud.

## 28 Nov, late: terminal-style mock-up (rule 6 overridden for the UI redesign only: "3-4 days, want to see the look first")
- docs/redesign/terminal.html (data: data.js + board.js from make_board.py; open via the `redesign-mockup` launch entry, then /terminal.html). Navy/amber style after
  superdesign.dev "Ledger Equities Desk". Start page cut from ~2,000 words to ~130 visible (detail in click-to-open
  sections and hover definitions). NOT approved yet; no site code changed.
- Postponed by Avish (rule 9: bring back at the next natural stop): the seed 1025 guess (crash or overshoot?).
- Still to agree: README pictures, the test/stress run, commits of the 92 uncommitted files.
- Round 2 (same night): market board + Dow biggest-days headlines on top, "saved data" text removed, scroll animations,
  full-width snapping herding slider, Settings drawer (S key), History log as cards with compare. Avish: "I like it a lot".
- Round 3: Story rebuilt in the 27 Nov mock-up's layout (stepper, one number per step, guess gate, live crowd in step 3,
  typewriter titles, confetti); Start: jump-to-crash, hover a trader, spotlight; Checks: playable chart per check +
  DATA table + CSV (numbers from web/numbers.json via make_board.py).

## 29 Nov: terminal redesign built into the real site (Avish approved the mock-up; reason: user first, demo-friendly)
- Every page: market board (explore.market_board, tested) + headline strip of the Dow's biggest days (common.board_html);
  "Saved data" text removed.
- Start: short hero + chips + crowd with "Jump to the crash"; evidence table (S&P vs herding vs value-only, medians of
  40); waits; how it works; the rest behind "Learn more" expanders. Crowd code moved to web/crowd.py (in SITE_MODULES).
- Story: one short line per step, details under "More detail"; live crowd in step 3; typing title, count-up, confetti.
- Test program: wide herding strip above the chart (styled st.slider, zones on the track); history log as cards with
  "Go back"; Settings groups with one-line hints; "Three things to try" are checkboxes (auto-tick + by hand; tested).
- Checks: "Pick a history" on checks 2 and 3, fall-size slider on check 4, "See the data" + CSV on every check.
- Stress test: fixed its All-markets table pick (the new data tables also have a tail column). 0 failures.
- NOT committed. Avish writes the commit message(s) (rule 5). Not pushed.

## 29 Nov night: OVERNIGHT BUILD of the approved mock-up docs/redesign/dashboard.html (Avish: "Yes, build it")
Finish line: all tests pass, stress test 0 failures, every number from explore/numbers.json, browser click-through,
nothing committed or pushed (Avish writes commit messages in the morning). Stages (tick as done):
1. [x] blue theme + orange frame + Inter font (common.PALETTES, .streamlit/config.toml)
2. [x] sidebar icon rail as the only navigation (st.navigation position sidebar); Test-program settings move onto the page
3. [x] Start in plain words (hero, crowd grid, evidence table, wait bars, how we checked, ready card, Learn more)
4. [x] Story: steps across the top, wide card, plain-word bridge in step 3 (careful buyers = value traders)
5. [x] Test program: three things to try at top, quote + Live + market picker, slider restyle, Play with the settings
6. [x] Checks "The data" tables shown; Sources: data timeline (explore.data_spans) + figures
7. [x] number tick animation (scramble + green/red flash), click to tick
8. [x] full tests + stress test + click-through; morning report here
Decisions made without Avish (overnight) are listed under "Decisions" below.
### Decisions
- Colors: mock-up palette, each pair checked against the readability tests (text 4.5:1, lines 3:1). DOWN is #D9666D
  (the mock-up's #C2585F failed 4.5:1 on black). Primary buttons are light gray; orange stays the frame only.
- Navigation: st.navigation(position="sidebar"), styled as a 96-px icon rail (orange H, icon over label, open page
  marked orange). On phones Streamlit keeps it behind the ☰ button. The old top-nav CSS rules are left in (harmless;
  tests still check them).
- Start: crowd is now a 25x20 dot grid; the buy/sell copycats use the site's up/down green and red (buying/selling
  is up/down pressure); expert names are in each legend's hover text. The three wait cards became bars (test updated:
  same three numbers). The full "Short answer" with every number stays, under Learn more.
- Number tick: one script in common.SITE_SCRIPT watches for numbers named data-k and ticks them when they change
  between redraws; any .num ticks on click. Board prices are named (board-<market>).
- Board: now a rounded card (test updated on purpose).
- Subagents (Avish: "use subagents"): Story, Test program, Checks+Sources built in parallel, one owner per file.
- Overnight result (29 Nov, ~2:30 am): ALL 8 STAGES DONE. Full suite 1,355 passed / 0 failed (slow tests included);
  web stress test 0 failures; browser click-through of all five pages, no script errors. NOT committed, NOT pushed.
- Start has no button under the board any more ("Start the story" is in its Ready card at the end; test updated).
- Manual (Start > Learn more) now says the settings are in "Play with the settings" under the chart (test updated).
- Test program agent: settings moved from the sidebar onto the page (Play with the settings card); new "New" seed
  button (tested). Story agent: steps across the top, 4-sd line, ants bands, runaway arrow, value-trader bridge line.
  Checks+Sources agent: "The data" cards (visible, with CSV), explore.data_spans (tested), timeline + figures.
- Small open item: on Checks, the "Download as CSV" button label is cut short in its narrow card.
- MORNING, for Avish: look at http://localhost:8501 (or the live site after a push), then write commit messages
  (suggested split: theme+rail / Start / Story / Test program / Checks+Sources / tests+notes). Rule 9 still open.
- 29 Nov morning: retest against the mock-up. Checklists read from the live pages: Start, Story, Test program, Checks
  match; Sources confirmed the night before. Gap found and fixed: the mock-up's motion was missing on the real site
  (glow under the mouse on cards, the orange scroll line, Start's sections fading in, numbers counting up). Added in
  common.SITE_SCRIPT; reveal works from positions on scroll (not IntersectionObserver, which background tabs pause), and
  a counted number always shows its real value after 1 s. Tests: 1,353 passed + the 2 that "timed out" pass alone;
  the timeouts came from the Mac's maintenance sleeps on battery (clock jumps past AppTest's 600 s limit). Stress test
  0 failures. NOT committed, NOT pushed.

## 29 Nov, afternoon: demo-award planning (no code changed)
- Avish's scope check: (a) live market board does not help the question (shows prices, not who copies whom) -> cut or
  hide; (b) All markets: keep, reason = same tail ~3 in other markets is a test the S&P-only fit was not tuned for;
  (c) number tick is decoration -> calm it (no casino red/green flash). Avish has not yet confirmed (b) in his own words.
- Agreed plan before Dec 1 (fixes only): 1. slider first on Start, terminal look pushed down, tick calmed;
  2. rehearse docs/demo_pitch.md (section 2 still needs Avish's own words); 3. Q&A drill (Claude plays a visitor).
- POSTPONED by Avish (rule 9, bring back at the next stop): the check "If herding strength stays the same but there
  are fewer trend chasers, crashes become ___ because ___." Also correct his crash mechanism: herding strength a1 is
  fixed; before a crash the chartist share z rises and the mood flips together (not "everyone buys so people sell").
- PARKED until after Dec 1 (rule 6): a "Great Depression" feature in the Test program. Open questions for Avish: 1929
  crash or the Depression? real 1929 prices beside a simulated crash (honest) vs a re-enactment (not possible)?
  not hidden (demo visitors won't find it); one sentence on how it helps the question.

## 29 Nov, afternoon: HerdCast top section built into the real Start page (NOT committed)
- Mock-up docs/redesign/refocus.html approved ("its good"), then built: web/start_hero.py + web/start_hero/index.html
  (static component; all motion in the browser), numbers from explore.start_hero() saved in web/hero.json
  (`python3 scripts/web_numbers.py --hero`; numbers.json untouched). Title "HerdCast": tab, rail logo, top bar, kicker.
- Builders ran on Sonnet, review on Opus (memory rule). The best-fit stop uses the exact fitted a1 (1.0844): 103 big days
  (the mock-up's 95 came from a rounded 1.08, so its chart and replay were two different markets).
- Opus review fixes (Avish typed `override:` on rule 2 for these, quiz promised after): the replay's closing sentence now comes
  from explore.replay_summary (tested): the fall runs from the highest price before the biggest one-day fall to the lowest at or
  after it (before, at 0.9, 1.0 and 1.2 it described an earlier stretch that missed the plunge); price-vs-value color line was
  behind a comment; reading lines follow the numbers ("Wilder." only when big days > best fit); "bell curve: 1.2" from
  explore.bell_big_days; dots and labels count big days as MORE than 4 sd; hover news only on its own point; chart day = move + 1.
- Tests: tests/test_start_hero.py (Python numbers), tests/test_start_hero_page.py (page). Full suite 1,445 passed; stress test 0.
- Still open: the older Start sections below the hero still say "Pretend market" / "Huge days" (WORDING.md); the number tick
  still flashes red/green (Avish earlier asked to calm it); commit messages are Avish's (rule 5).

## 29 Nov, evening: fixes after the HerdCast build (not committed yet)
- Start page wording now follows WORDING.md (no "Pretend market", "Huge days", "copycats" on Start; Story still says "copycats").
- Side rail: links 87 px wide (were 35), light-blue outline for the open page, light-blue hover glow (Avish chose blue
  although blue also means value traders). Avish's logo redrawn as web/logo.svg, put in the page by SITE_SCRIPT, stripes wave.
- Number tick: slides old -> new value (no random digits, gray highlight instead of green/red), with a 0.4 s timer so it
  always lands on the real value when frames are paused. Crowd: resize listener removed once the crowd leaves the page.
- Open: the "✓ yes" next to a 3.10 tail exponent while the target reads 2.6 to 3.0 (it means "closest of three");
  on narrow windows the rail covers the page's left edge.
- Journal size: journal/1769bda2-...jsonl is 95.2 MiB; GitHub refuses files over 100 MiB. Avish chose a size alarm
  (tests/test_journal_hook.py fails above 96 MiB) over Git LFS. Avoid reopening session 1769bda2.
- 29 Nov, night (Avish typed override for the new features): replay price line kept clear of its label; hard words get a
  circled ? with a bubble kept on screen (replaced the orange dotted underline); the Start question types itself out;
  searched markets show a past-year line (common.year_html). Live site checked page by page against localhost: same.
- Slider stays at 6 stops (Avish: "it allows to accurately show the graphs without making any mistakes"): with 27 stops
  of one simulated history each, neighbours jumped (biggest fall -22.6 sd at 0.96, -7.2 sd at 0.98).
