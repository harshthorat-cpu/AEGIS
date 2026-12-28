# Satellite Navigation Messages: Beginner Notes

## 1. The basic idea

A satellite keeps repeating a slow data message. It answers:

| Item | Question it answers |
|---|---|
| Sync pattern | Where does a block start? |
| Time | When was this sent? |
| Clock correction | How wrong is the satellite clock? |
| Ephemeris | Exactly where is this satellite? |
| Almanac | Roughly where are the others? |
| Health | Can I trust this satellite? |

```mermaid
flowchart LR
  A[Radio signal] --> B[Lock on code and carrier] --> C[Find sync] --> D[Fix errors and check] --> E[Read fields] --> F[Calculate position]
```

**Words to know:** *bit* is real data. *Symbol* is what is sent after error coding (often 2 symbols per bit). *bps* is bits per second.

### All systems at a glance

| System | Main civil message | Organisation | Full almanac |
|---|---|---|---|
| GPS | LNAV, 50 bps | 25 frames x 5 subframes x 10 words | 12.5 min |
| GLONASS | L1OF, 50 bps | 5 frames x 15 strings | 2.5 min |
| Galileo | I/NAV, 250 symbols/s | 24 subframes x 15 pages | 12 min |
| BeiDou D1 / D2 | 50 / 500 bps | 24 / 120 frames x 5 subframes | 12 / 6 min |
| NavIC L5 | 50 symbols/s | 4 subframes per master frame | No fixed cycle like GPS |
| QZSS | Same as GPS LNAV | Same as GPS | 12.5 min |

GPS L2C and L5 (CNAV) use flexible **message types** instead of fixed pages.

## 2. GPS (USA): learn this first

L1 C/A, LNAV, 50 bps.

```mermaid
flowchart TD
  S["Full message: 25 frames, 12.5 min"] --> F["Frame: 5 subframes, 30 s"]
  F --> SF["Subframe: 10 words, 6 s"]
  SF --> W["Word: 30 bits"]
```

| Subframe | Content |
|---|---|
| 1 | Clock correction, health |
| 2, 3 | Ephemeris |
| 4, 5 | Almanac, ionosphere, UTC |

Every subframe begins with **TLM** (sync) and **HOW** (time).

**Why is GPS so long?** 25 frames x 1500 bits at 50 bps = 750 s = 12.5 min.

**For a position fix** you need time, clock correction, ephemeris and health from at least 4 satellites of one system. You don't need the full almanac. With a strong signal, clock and ephemeris take about 18 to 30 s.

**Stored for a faster next start:** last position, time, almanac and still-valid ephemeris.

## 3. GLONASS (Russia)

L1OF, 50 bps.

![GLONASS message structure](https://gssc.esa.int/navipedia/images/thumb/9/9e/GLONASS_navigation_message_structure.png/400px-GLONASS_navigation_message_structure.png)

*Figure: Navipedia (source: GLONASS ICD). [Open the page](https://gssc.esa.int/navipedia/index.php/GLONASS_Navigation_Message)*

```
Superframe (2.5 min) = 5 frames
Frame      (30 s)    = 15 strings
String     (2 s)     = 1.7 s data (85 bits) + 0.3 s time mark
```

| Strings | Content |
|---|---|
| 1 to 4 | This satellite: position, velocity, acceleration, clock, health |
| 5 | System time |
| 6 to 15 | Almanac, 2 strings per satellite (frame 5 has 2 spare strings) |

**Special:** sends X, Y, Z directly; each satellite uses its own frequency (FDMA); time is UTC + 3 h; frame of reference is PZ-90.

### Think of it as a book
Superframe = book, frame = chapter (30 s), string = page (2 s).

- Strings 1 to 4 are about the sending satellite, so they repeat every 30 s.
- Frames 1 to 4 give the almanac of 20 satellites (5 each). Frame 5 gives the last 4, and its 2 spare strings carry extra time corrections.

**The 85 bits of a string:** 1 idle bit (0) + 4 string number + 72 information + 8 Hamming check bits. The time mark shows where the string ends.

**Position data:** updated every 30 min. The receiver works forward or backward from it to the time it needs.

### More things to know
- Frequency: f = 1602 MHz + k x 0.5625 MHz, k = -7 to +6. All satellites use the same code.
- Time: UTC + 3 h, including leap seconds.
- PZ-90 differs very slightly from GPS's WGS-84; precise work converts between them.
- **t_b:** the time the position data is valid for, in 15 min steps.
- **Bn:** health flag. Don't use an unhealthy satellite.
- The bits use a 100 Hz meander and relative (differential) coding.

**Decoding chain:** signal -> remove meander -> find time mark -> undo relative coding -> Hamming check -> read string number.

## 4. Galileo (Europe)

I/NAV on E1.

![Galileo I/NAV structure](https://gssc.esa.int/navipedia/images/1/17/INAV.png)

*Figure: Navipedia. [Open the page](https://gssc.esa.int/navipedia/index.php/Galileo_Navigation_Message)*

```
Frame    (720 s) = 24 subframes
Subframe (30 s)  = 15 pages
Page     (2 s)   = even part (1 s) + odd part (1 s)
Part             = 10 sync symbols + 240 data symbols
```

| Word type | Content |
|---|---|
| 1 to 4 | Ephemeris (4 also has clock) |
| 5 | Ionosphere, health, time |
| 6 | UTC conversion |
| 7 to 10 | Almanac |

**Special:** data is interleaved and convolution coded (use a Viterbi decoder); check the CRC; combine words 1 to 4 only if their IOD matches.

There is also **F/NAV** on E5a: 12 subframes × 5 pages × 10 s = 600 s.

### Page by page
Frame = book, subframe = chapter (30 s), page = sheet (2 s).

After removing error coding and joining the even and odd parts, you get a **128-bit word**, plus extra fields and a CRC.

- CDMA like GPS, with Keplerian orbit parameters.
- Convolutional code (rate 1/2) with interleaving, so one symbol is not one bit.
- Coordinates: GTRF. Time: Galileo System Time.
- Newer word types give faster and more robust fixes.
- Read the **word type**, not the page position.

**Decoding chain:** find sync -> de-interleave -> Viterbi -> join even and odd -> check CRC -> read word type.

## 5. BeiDou (China)

B1I signal.

| | D1 | D2 |
|---|---|---|
| Satellites | MEO, IGSO | GEO |
| Speed | 50 bps | 500 bps |
| Superframe | 24 frames, 12 min | 120 frames, 6 min |
| Extra | Basic navigation | Also integrity and corrections |

```
D1: Superframe = 24 frames
    Frame (30 s) = 5 subframes
    Subframe (6 s) = 10 words x 30 bits
    Starts with preamble 11100010010, then ID and time (SOW)
```

Subframe 1: clock and health. Subframes 2, 3: ephemeris. Subframes 4, 5: almanac and time offsets.

**Special:** BCH(15,11) error correction; D1 has a 20-bit secondary code; BDT is 14 s behind GPS time.

Original figures: [BeiDou ICD 2.0, section 5](https://gge.ext.unb.ca/Resources/beidou_icd_english_ver2.0.pdf)

### More on BeiDou
- Superframe = book, frame = chapter, subframe = page.
- D1 almanac and time offsets are spread across the 24 frames.
- D2 also carries ionosphere grid data to improve accuracy.
- Coordinates: CGCS2000. GEO position calculation needs an extra rotation step.
- Newer signals such as B1C use CNAV messages, so learn D1 first.

## 6. NavIC (India)

**L5 and S band**

```
Master frame (48 s) = 4 subframes
Subframe (12 s)     = 600 symbols at 50 symbols/s
```

Subframes 1 and 2 carry clock and ephemeris. Subframes 3 and 4 carry **message types** (almanac, ionosphere, time and more).

**L1** (newer, different)

```
Frame (18 s) = 1800 symbols at 100 symbols/s
  Subframe 1: 52 symbols   -> time of interval
  Subframe 2: 1200 symbols -> clock and ephemeris
  Subframe 3: 548 symbols  -> message types
```

Original figures: [L5/S ICD](https://www.isro.gov.in/media_isro/pdf/SateliteNavigation/irnss_sps_icd_version1.1-2017.pdf), [L1 ICD](https://www.isro.gov.in/media_isro/pdf/SateliteNavigation/NavIC_SPS_ICD_L1_final.pdf)

## 7. QZSS (Japan)

Its L1 C/A message uses the same layout as GPS.

## 8. One-page revision

| System | Block to remember | Orbit sent as | Key idea |
|---|---|---|---|
| GPS | 5 subframes, 30 s | Keplerian | The base model |
| GLONASS | 15 strings, 30 s | X, Y, Z | FDMA |
| Galileo | 15 pages, 30 s | Keplerian | Word types |
| BeiDou D1 | 5 subframes, 30 s | Keplerian | GPS-like |
| NavIC L5 | 4 subframes, 48 s | Keplerian | Message types |

## Quick self-test

1. What is the difference between ephemeris and almanac?
2. Which system sends X, Y, Z position?
3. How long is one GPS subframe?

*Answers: (1) precise orbit of one satellite vs rough orbits of all; (2) GLONASS; (3) 6 s.*
