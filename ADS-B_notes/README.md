# ADS-B Complete Study Notes (Beginner-Friendly Guide)

> **Primary Sources:** *The 1090 Megahertz Riddle* by Junzi Sun (TU Delft, CC BY-NC-SA 4.0), Martin Strohmeier et al. (*"On the Security of the Automatic Dependent Surveillance-Broadcast Protocol"*, IEEE Communications Surveys & Tutorials), and the OpenSky Network / `pyModeS` documentation.

**Learning flow:** What is ADS-B → Radar vs. ADS-B → Radio Signal (1090 MHz PPM) → Bits & Hex Primer → Inside a 112-Bit Message → Decoding Real Messages → Receiving with RTL-SDR & `pyModeS` → AEGIS Security (Spoofing & Detection) → Glossary

---

## Part 1: What is ADS-B?

**ADS-B** stands for **Automatic Dependent Surveillance–Broadcast**. Break down those four words and you already understand the whole system:

- **Automatic:** It works on its own. Neither the pilot nor air traffic control has to press a button.
- **Dependent:** It *depends* on the aircraft's onboard navigation system (usually **GNSS / GPS**) to know where the plane is.
- **Surveillance:** It lets air traffic controllers and other pilots keep track of aircraft in the sky.
- **Broadcast:** The plane shouts its information out loud on **1090 MHz** to *anyone* who is listening — ground stations, nearby aircraft, and even hobbyists with a $30 USB radio.

![How ADS-B works end to end](./images/01-how-adsb-works.png)

### Everyday Analogy
Think of sharing your **live location** on your phone — except instead of sharing it privately with one friend, the airplane shares its live location, altitude, and speed **publicly with everyone within ~300–400 km**. There is **no password and no encryption**, which is why websites like Flightradar24 and the OpenSky Network can show live planes worldwide — and why **ADS-B security is a major focus of AEGIS**.

### Two Quick Terms You'll Hear
- **ADS-B Out:** The aircraft *transmitting* its own position/speed (required on most commercial aircraft worldwide).
- **ADS-B In:** The aircraft *receiving* broadcasts from nearby planes (plus weather/traffic info) to show them on the cockpit display.
- **1090ES vs. UAT:** Almost all commercial airliners globally use **1090ES** (*1090 MHz Extended Squitter*, covered in these notes). In the USA, small private planes flying below 18,000 ft can alternatively use **UAT** (*Universal Access Transceiver*) on 978 MHz.

---

## Part 2: How ADS-B Differs from Radar

Before ADS-B, air traffic control relied on **Primary Radar** and **Secondary Radar**. Comparing all three makes it clear why aviation moved to ADS-B — and what security trade-off it created:

![Comparison of Primary Radar, Secondary Radar, and ADS-B](./images/02-radar-vs-adsb.png)

| System | How It Finds the Plane | Update Speed | Security Trade-Off |
| --- | --- | --- | --- |
| **Primary Radar (PSR)** | Bounces raw radio waves off the plane's metal body | Slow (4–12 sec sweep) | **Hard to spoof** (relies on a real physical echo), but gives no flight ID or altitude |
| **Secondary Radar (Mode S / SSR)** | Ground asks on **1030 MHz** → plane replies on **1090 MHz** | Every radar sweep (4–12 sec) | Gives ID & altitude, but only talks when asked |
| **ADS-B (1090ES)** | Plane automatically broadcasts its own GPS location on **1090 MHz** | Fast (**~2 times/sec**) | Accurate, cheap, and global — **but receivers must trust what the plane claims** |

> **Key idea:** A message sent *without being asked* is called a **squitter**. ADS-B uses a longer 112-bit version called an **Extended Squitter** — that's where the name **1090ES** comes from.

---

## Part 3: How ADS-B Travels Through the Air (1090 MHz Radio Signal)

Before a computer ever sees text or numbers, an ADS-B message is a tiny burst of radio energy lasting only **120 microseconds** (0.00012 seconds!).

1. **Frequency:** **1090 MHz** (a UHF radio channel). Because these radio waves travel roughly in straight lines (**line of sight**), hills, buildings, and the curve of the Earth limit how far a ground receiver can hear — typically **250–400 km** for a plane cruising at 35,000 ft.
2. **Speed:** **1 Mbps** (1 million bits per second), meaning **each bit takes exactly 1 microsecond (µs)**.
3. **Structure of one burst (120 µs total):**
   - **8 µs Preamble:** Four sharp radio pulses at fixed times (`0`, `1.0`, `3.5`, and `4.5 µs`). Receivers constantly watch for this exact rhythm — like hearing *"Hey! Listen up!"* before someone speaks.
   - **112 µs Data Block:** The actual **112 bits** of the ADS-B message.
4. **How `1` and `0` are sent (PPM — Pulse Position Modulation):**
   Each 1 µs bit window is split into two halves of **0.5 µs**:
   - **Bit `1`:** Radio pulse in the **first half**, silent in the second half (`HIGH → LOW`).
   - **Bit `0`:** Silent in the first half, radio pulse in the **second half** (`LOW → HIGH`).

![1090 MHz PPM preamble and data waveform](./images/03-ppm-signal-1090mhz.png)

> **Why RTL-SDR samples at 2 MSPS:** Because each half-bit is `0.5 µs`, sampling at **2 million samples per second (2 MHz)** takes at least one sample in the first half and one in the second half — making it easy to compare which half is louder!

---

## Part 4: 1-Minute Crash Course on Bits & Hex (Read Before Decoding!)

When decoding software captures those 112 radio pulses, writing 112 ones and zeros (`1000110101001000...`) is unreadable for humans. So ADS-B tools display messages in **hexadecimal (hex)** — a compact shorthand where **1 hex character = 4 binary bits**.

| Hex | Decimal | 4-Bit Binary | | Hex | Decimal | 4-Bit Binary |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | 0 | `0000` | | `8` | 8 | `1000` |
| `1` | 1 | `0001` | | `9` | 9 | `1001` |
| `2` | 2 | `0010` | | `A` | 10 | `1010` |
| `3` | 3 | `0011` | | `B` | 11 | `1011` |
| `4` | 4 | `0100` | | `C` | 12 | `1100` |
| `5` | 5 | `0101` | | `D` | 13 | `1101` |
| `6` | 6 | `0110` | | `E` | 14 | `1110` |
| `7` | 7 | `0111` | | `F` | 15 | `1111` |

Because `112 bits ÷ 4 = 28`, every ADS-B message is written as **28 hex characters**.

### Practice: Reading the First Byte `8D`
Almost every ADS-B message you will ever see starts with **`8D`**. Here is why:

![Turning hex 8D into DF=17 and CA=5](./images/04-hex-to-binary.png)

1. `8` becomes `1000`, and `D` (13) becomes `1101` → together they are `10001101` (8 bits).
2. ADS-B rules say the **first 5 bits** are the **Downlink Format (DF)**: `10001₂ = 16 + 1 = 17` (**standard ADS-B**!).
3. The **next 3 bits** are the **Capability (CA)**: `101₂ = 4 + 1 = 5` (**aircraft is airborne**).

That's the entire trick behind decoding ADS-B: **turn hex into bits → slice into fields → convert each slice into a number or letter.**

---

## Part 5: Anatomy of One 112-Bit ADS-B Message

Every 112-bit ADS-B message is divided into **5 fixed parts**. Imagine it like a **postal parcel**:

![Anatomy of a 112-bit ADS-B message with the parcel analogy](./images/05-message-structure.png)

Let's inspect a real message from Junzi Sun's book:
```text
8D   4840D6   202CC371C32CE0   576098
──   ──────   ──────────────   ──────
DF+CA  ICAO         ME           PI
```

| Part | Bits | Parcel Analogy | Meaning |
| --- | :---: | --- | --- |
| **DF** (Downlink Format) | 1–5 (5 bits) | Parcel type | Identifies the message kind. **`DF = 17`** is ADS-B from a Mode S transponder (`DF = 18` is ADS-B from non-transponder gear like airport ground vehicles). |
| **CA** (Capability) | 6–8 (3 bits) | Sender status | Transponder capability/state (`4` = on ground, `5` = airborne, `6` = either). |
| **ICAO Address** | 9–32 (24 bits) | Sender ID / License plate | A unique 6-hex-character ID permanently assigned to that specific airframe (e.g. `4840D6` is a KLM Boeing 737). |
| **ME** (Message) | 33–88 (56 bits) | What's inside the box | The actual flight data (name, position, altitude, or speed). |
| **PI** (Parity / CRC) | 89–112 (24 bits) | Tamper / damage seal | A **CRC-24 error check** to detect bits corrupted by radio noise. |

### The Type Code (TC): Which Rulebook to Use?
Because the **ME** field is always 56 bits long, it can't hold name, position, AND speed all at once. Instead, the plane sends separate messages and puts a **5-bit Type Code (TC)** at the very start of **ME** (bits 33–37) so the receiver knows how to read the remaining 51 bits:

| Type Code (TC) | What This Message Carries | Typical Broadcast Rate (Airborne) |
| :---: | --- | --- |
| **1–4** | Aircraft **name (callsign)** and size category | Once every ~5 seconds |
| **5–8** | **Surface position** (on the ground / runway) | ~0.2–2 times per second |
| **9–18** | **Airborne position** (with barometric/air-pressure altitude) | ~2 times per second |
| **19** | **Airborne velocity** (speed, direction, climb/descent) | ~2 times per second |
| **20–22** | **Airborne position** (with GPS/GNSS height) | ~2 times per second |
| **28** | **Aircraft status** (e.g., emergency / squawk code) | On event / ~0.2 Hz |
| **29** | **Target state** (autopilot selected altitude & heading) | ~0.8 Hz |
| **31** | **Operation status** (ADS-B version & accuracy metrics) | ~0.4 Hz |

---

## Part 6: Decoding Each Message Type (Worked Examples)

### 6.1 Aircraft Callsign & Category (`TC 1–4`)
Let's finish decoding our real message: `8D 4840D6 202CC371C32CE0 576098`.

Its **ME** payload is `202CC371C32CE0` (56 bits):
1. **First 5 bits (`00100₂ = 4`) → `TC = 4`** (Aircraft identification).
2. **Next 3 bits (`000₂ = 0`) → `EC = 0`** (Emitter Category — combined with TC, this tells you if the aircraft is light, heavy, a helicopter, a glider, etc. For example, `TC=4, EC=5` is a heavy airliner and `TC=4, EC=7` is a helicopter).
3. **Remaining 48 bits → 8 characters of 6 bits each.** Each 6-bit number maps to a simple lookup table (`1–26` = `A–Z`, `48–57` = `0–9`, `32` = space):

| Character # | 6-Bit Binary | Decimal Value | Lookup Result |
| :---: | :---: | :---: | :---: |
| 1 | `001011` | 11 | **K** |
| 2 | `001100` | 12 | **L** |
| 3 | `001101` | 13 | **M** |
| 4 | `110001` | 49 | **1** |
| 5 | `110000` | 48 | **0** |
| 6 | `110010` | 50 | **2** |
| 7 | `110011` | 51 | **3** |
| 8 | `100000` | 32 | *(space)* |

Result: Flight **`KLM1023`**!

---

### 6.2 Airborne Position & Altitude (`TC 9–18` and `20–22`)

#### Why Position Uses Two Messages (Even + Odd CPR Grids)
Latitude and longitude require high precision, and fitting exact global coordinates into 51 bits alongside altitude is tight. So ADS-B uses **CPR (Compact Position Reporting)** — a clever compression trick:

- Imagine slicing the Earth into a grid of boxes. One ADS-B position message tells you **where the plane is inside a box** (using 17 bits for latitude and 17 bits for longitude), **not which box on Earth it is in**.
- To remove the ambiguity, the plane alternates between two slightly different grids:
  - **Even frame** (`CPR flag = 0`): uses **60 latitude zones** around the Earth (`6.0°` tall each).
  - **Odd frame** (`CPR flag = 1`): uses **59 latitude zones** around the Earth (`~6.1°` tall each).

![How Even and Odd CPR grids narrow down a single unique location](./images/06-cpr-even-odd-grid.png)

Because the two grids have slightly different box sizes, **only one spot on Earth matches both clues at the same time**:
- **Global decoding (Even + Odd pair):** Works anywhere on Earth with zero prior knowledge, as long as both messages arrived close in time (typically within **10 seconds**, before the plane moves too far).
- **Local decoding (1 message only):** Works with a single even *or* odd frame if you already know a nearby reference location (like your own receiver or the plane's last position) within **180 nautical miles (~333 km)**.

#### Real Example (Even + Odd Pair)
- **Even frame:** `8D40621D58C382D690C8AC2863A7` (`TC = 11`, `CPR flag = 0`)
- **Odd frame:**  `8D40621D58C386435CC412692AD6` (`TC = 11`, `CPR flag = 1`)
- **Decoded position:** **`52.2572° N, 3.9194° E`** (over the North Sea off the Dutch coast).

#### Decoding Barometric Altitude
Inside the same message (`...58C382...`), 12 bits store the altitude: `110000111000`.
1. Check bit 8 (the **Q-bit**): here it is **`1`**, meaning altitude is encoded in **25-foot steps** (if `Q = 0`, it uses 100-foot Gray-coded steps).
2. Remove the Q-bit to get the 11-bit integer: `11000011000₂ = 1560`.
3. Apply the formula:
   $$\text{Altitude} = 25 \times N - 1000 = 25 \times 1560 - 1000 = \mathbf{38{,}000\text{ ft}}$$
   *(Why subtract `1000`? So the system can represent airports located below sea level, such as near the Dead Sea or Death Valley!)*

---

### 6.3 Surface / Ground Position (`TC 5–8`)
When a plane is taxiing on the runway or apron, it switches to `TC 5–8`:
- **No altitude** (it's on the ground!).
- **Finer CPR resolution** (zoomed-in grid covering 90° instead of 360°, so controllers can tell which taxiway the plane is on; decoding needs a reference point like the airport's coordinates).
- **Movement (ground speed)** via a non-linear lookup table (e.g., encoded value `41` → **17 knots**) and **Ground track** (direction of travel, e.g., `33 × 360 ÷ 128 = 92.8°`, roughly due east).

---

### 6.4 Airborne Velocity (`TC 19`)
Velocity messages tell you **how fast**, **which direction**, and **whether the plane is climbing or descending**.

- **Subtypes 1 & 2 (Ground speed):** Most common. Sends velocity split into **East–West** and **North–South** components (Subtype 2 is for supersonic aircraft).
- **Subtypes 3 & 4 (Airspeed + compass heading):** Fallback used when satellite navigation (GNSS) isn't available.
  - *Analogy:* **Airspeed** is how fast you walk on an airport moving walkway; **ground speed** is how fast you actually move past the terminal walls (air speed + wind).

#### Real Example: `8D485020994409940838175B284F`
The bits decode to: `Subtype = 1`, **8 knots West**, **159 knots South**, and vertical rate value `14` with sign `1` (descending).

![Combining West and South velocity components using a right triangle](./images/07-velocity-vector.png)

- **Total ground speed:** $\sqrt{8^2 + 159^2} = \mathbf{159.2\text{ knots}}$ ($\approx 295\text{ km/h}$)
- **Direction (track angle):** Due South is `180°`; moving slightly West nudges it to **`182.9°`**.
- **Vertical rate:** $-(14 - 1) \times 64 = \mathbf{-832\text{ ft/min}}$ (descending).

---

### 6.5 Versions, Data Trust Scores (`TC 31`), and Error Check (`PI`)

#### ADS-B Versions
Not all planes carry the exact same hardware generation:
- **Version 0:** Original edition (usually does not broadcast `TC 31`).
- **Version 1:** Added aircraft status (`TC 28`), operation status (`TC 31`), and accuracy/integrity indicators.
- **Version 2 (modern standard):** Refined and expanded the quality indicators.

#### Can We Trust a Plane's Reported Accuracy?
Remember the **blue dot with a circle around it** on Google Maps? A tiny circle means GPS is very accurate; a huge circle means it's rough. ADS-B broadcasts four numbers that work the same way:

| Metric | Plain-English Question It Answers |
| --- | --- |
| **NUC** *(Version 0)* | How uncertain is the position/speed overall? |
| **NAC** *(Versions 1–2)* | **Accuracy:** How close is the reported position to the real one (95% of the time)? |
| **NIC** *(Versions 1–2)* | **Integrity radius:** Within what containment radius can we safely rely on this position? |
| **SIL** *(Versions 1–2)* | **Safety probability:** How unlikely is the plane to be outside that NIC radius? |

#### Error Check (`PI` — Last 24 Bits)
The last 24 bits hold a **CRC-24 (Cyclic Redundancy Check)** checksum computed from the first 88 bits using a fixed generator polynomial (`0x1FFF409`).
- The receiver runs the same math on the received 112 bits.
- **Remainder = `0`:** The bits arrived intact without radio corruption.
- **Remainder ≠ `0`:** At least one bit was flipped (e.g., two planes transmitted at the exact same microsecond and collided). Discard or carefully repair it.

> **Crucial beginner realization:** CRC is an **accidental error check**, **NOT** a security check! Because the CRC formula is completely public, an attacker can easily generate a 100% valid CRC for a completely fake airplane.

---

## Part 7: Receiving & Decoding ADS-B Yourself (`RTL-SDR` + `pyModeS`)

Anyone can legally **listen** to live 1090 MHz ADS-B broadcasts for about $30:

1. **Antenna:** A simple vertical quarter-wave rod tuned to 1090 MHz is only **6.9 cm** long ($\lambda/4 = c / (4 f)$).
2. **SDR Receiver:** An **RTL-SDR** USB dongle sampling at **2 MSPS** (or 2.4 MSPS).
3. **Decoder Software:** **`dump1090`** (C/CLI live receiver & map) or **`pyModeS`** (Python library by Junzi Sun — ideal for data science & AEGIS).

### Quick Python Example with `pyModeS`
Here is how you decode all three real messages from these notes in Python:

```python
import pyModeS as pms

# 1. Aircraft Callsign (TC = 4)
msg_id = "8D4840D6202CC371C32CE0576098"
print("CRC remainder (0 = valid):", pms.crc(msg_id))
print("DF:", pms.df(msg_id))                    # 17 (ADS-B)
print("ICAO:", pms.adsb.icao(msg_id))           # 4840D6
print("Type Code:", pms.adsb.typecode(msg_id))  # 4
print("Callsign:", pms.adsb.callsign(msg_id))   # KLM1023_

# 2. Airborne Position + Altitude (Even + Odd pair, TC = 11)
msg_even = "8D40621D58C382D690C8AC2863A7"
msg_odd  = "8D40621D58C386435CC412692AD6"
print("Altitude (ft):", pms.adsb.altitude(msg_even))                 # 38000
print("Lat, Lon:", pms.adsb.position(msg_even, msg_odd, 0, 1))       # (52.2572, 3.9194)

# 3. Airborne Velocity (TC = 19)
msg_vel = "8D485020994409940838175B284F"
spd, hdg, vr, spd_type = pms.adsb.velocity(msg_vel)
print(f"Speed: {spd} kt | Heading: {hdg}° | Vertical Rate: {vr} ft/min")
# Output: Speed: 159 kt | Heading: 183° | Vertical Rate: -832 ft/min
```

*(Note: `pyModeS` v2.x uses modular calls like `pms.adsb.callsign(msg)` shown above. Newer `pyModeS` v3.x also adds a unified `pms.decode(msg)` dictionary API.)*

---

## Part 8: AEGIS Project Link — ADS-B Spoofing, Jamming & Detection (Phase 2)

Just like civilian GNSS (Paper #1 of AEGIS), **ADS-B was designed for safety and openness, not cybersecurity**. Because 1090ES broadcasts have **no encryption and no cryptographic signature**, the protocol is exposed to serious RF attacks (extensively surveyed by Strohmeier et al., *IEEE Communications Surveys & Tutorials*).

![ADS-B passive receive chain vs. spoofing attacks and AEGIS defenses](./images/08-receiver-and-attacks.png)

### How ADS-B Connects Directly to GNSS Spoofing
Notice the chain reaction: because ADS-B is **Dependent** on GPS/GNSS, **spoofing an aircraft's GPS automatically causes the aircraft's own real transponder to broadcast false ADS-B coordinates!** On top of that, an attacker can directly attack the 1090 MHz link itself:

| Attack Type | What the Attacker Does | Impact |
| --- | --- | --- |
| **1. Ghost Aircraft Injection** | Crafts fake 112-bit frames (with a fake ICAO and a valid CRC) on 1090 MHz | Non-existent "ghost" planes appear on ATC and cockpit screens |
| **2. Trajectory / Position Spoofing** | Modifies or injects messages using a real aircraft's ICAO address | Makes a real plane appear to teleport, climb, or fly off course |
| **3. Flooding / Denial of Service** | Broadcasts hundreds of fake planes at once | Clutters screens and triggers false collision alerts (TCAS/ATC confusion) |
| **4. Jamming / Message Deletion** | Sends noise or destructive pulses on 1090 MHz | Hides real aircraft from ground receivers |
| **5. Replay Attack** | Records genuine ADS-B traffic and rebroadcasts it later | Replays realistic-looking flights with authentic callsigns and flight profiles |

### How Defenders & AI Catch ADS-B Attacks (AEGIS Paper #2)
Because changing every airplane's transponder worldwide to add encryption takes decades, researchers rely on **receiver-side anomaly detection**:

```mermaid
flowchart LR
  A["1090 MHz Signal / OpenSky Feed"] --> B["Decode 112-bit Frame (pyModeS)"]
  B --> C{"CRC-24 == 0?"}
  C -- "No" --> D["Drop Corrupted Frame"]
  C -- "Yes" --> E["AEGIS Detection Layers"]
  E --> F["1. Physics / Kinematics\n(Impossible speed, climb, teleport)"]
  E --> G["2. MLAT (TDOA)\n(Verify true RF origin across receivers)"]
  E --> H["3. RF Fingerprinting\n(RSSI, Doppler, hardware quirks)"]
  E --> I["4. AI / ML Classifier\n(Train on normal + spoofed tracks)"]
```

1. **Kinematic & Physics Checks (Single Receiver):** Real aircraft obey physics. A Boeing 737 cannot teleport 50 km in 1 second, climb at 25,000 ft/min, or report a position jump that contradicts its own `TC 19` velocity vector.
2. **Multilateration — MLAT (Multi-Receiver):** Instead of trusting the coordinates *inside* the message, 4+ time-synchronized ground receivers measure the exact **Time Difference of Arrival (TDOA)** of the radio wave to triangulate *where the transmitter physically sits*. If a message claims to be at 35,000 ft over the ocean while MLAT proves the signal came from a rooftop SDR in the city, it is immediately exposed as a spoof. *(Limit: expensive and unavailable over oceans/rural areas.)*
3. **Physical-Layer / RF Fingerprinting:** Analyzing signal strength (**RSSI**), **Doppler shift**, carrier frequency offset, and subtle transmitter hardware imperfections to tell if two messages with the same ICAO actually came from two different radios.
4. **AI / Machine Learning Detection (AEGIS Phase 2):** Using large real-world datasets from the **OpenSky Network** combined with realistic synthetic spoofing injections (ghost tracks, gradual drift, replay, jump attacks) to map **exact failure boundaries** — just like our GNSS Sim-to-Real work!

> **Strict Safety & Legal Rule (AEGIS):** **Passive receiving** on 1090 MHz is legal for study and research, while **transmitting fake ADS-B or GNSS signals over the air is strictly illegal** and endangers aviation safety. Any future AEGIS hardware experiments must be **100% wired/cabled** using a **DC block + 50–60 dB RF attenuator** directly between transmitter and receiver — never an antenna.

---

## Part 9: Beginner Glossary & Quick Cheat Sheet

| Term | Simple Meaning |
| --- | --- |
| **1090ES** | ADS-B on 1090 MHz using 112-bit Extended Squitter frames (global airline standard) |
| **Transponder** | The aircraft radio that broadcasts Mode S and ADS-B messages |
| **Squitter** | A radio message sent automatically *without* being questioned by radar first |
| **PPM** | Pulse Position Modulation — sends bit `1` as `HIGH→LOW` and bit `0` as `LOW→HIGH` |
| **Preamble** | The fixed 8 µs 4-pulse wake-up pattern at the start of every ADS-B burst |
| **ICAO Address** | Permanent 24-bit (6-hex-char) ID unique to one aircraft airframe |
| **Callsign** | Flight name shown to ATC (e.g., `KLM1023`), up to 8 characters |
| **Type Code (TC)** | First 5 bits of `ME`; tells the receiver what kind of data the message holds |
| **CPR** | Compact Position Reporting — compresses coordinates using alternating Even & Odd grids |
| **CRC-24** | 24-bit checksum (`PI` field) that detects radio bit errors — *not* cryptographic security |
| **Knot (kt)** | 1 nautical mile per hour ($\approx 1.852\text{ km/h}$) |
| **Squawk** | 4-digit octal code assigned by ATC to identify or flag emergencies (e.g., `7700`) |
| **MLAT (TDOA)** | Locating a transmitter by comparing microsecond arrival times at multiple receivers |
| **OpenSky Network** | Non-profit global crowdsourced ADS-B receiver network providing open research data |

---

## References & Licence

- **Junzi Sun**, *The 1090 Megahertz Riddle: A Guide to Decoding Mode S and ADS-B Signals* (TU Delft, 2021) — [mode-s.org](https://mode-s.org/decode/)
- **Martin Strohmeier, Vincent Lenders, Ivan Martinovic**, *"On the Security of the Automatic Dependent Surveillance-Broadcast Protocol"*, IEEE Communications Surveys & Tutorials (2015)
- **OpenSky Network** — [opensky-network.org](https://opensky-network.org/) & **`pyModeS`** — [github.com/junzis/pyModeS](https://github.com/junzis/pyModeS)

*These notes are newly rewritten for beginners and AEGIS research, with newly generated diagrams. Adapted from Junzi Sun's open-access textbook under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).*
