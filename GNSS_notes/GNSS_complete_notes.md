# GNSS complete study notes

Sources: NovAtel intro, Trimble GPS 101, Septentrio, YouTube receiver videos, and Psiaki and Humphreys.

**Learning flow:** GNSS basics → positioning → signals and errors → receiver → jamming and spoofing → attacks → defenses → glossary

# Part 1: What is GNSS?
A GNSS is "a network of satellites broadcasting timing and orbital information used for navigation and positioning." Satellites report where they are and what time it is, and your device uses this to find your location by trilateration with at least 4 satellites.

![The three segments](images/01_segments.png)

| Segment | What it is | Analogy |
|---|---|---|
| Space | Satellites about 20,000–37,000 km up, broadcasting who they are, time, orbit and health | The lighthouse |
| Control | Ground stations worldwide that check each satellite's claimed position against models and correct orbital drift | The lighthouse keeper |
| User | Your antenna and receiver, which compute position | You, holding the map |

**Constellations:** GPS (USA), GLONASS (Russia), Galileo (Europe) and BeiDou (China) are global. QZSS (Japan) and IRNSS/NavIC (India) are regional. Modern receivers track several at once for better accuracy.

**History:** 1957 Sputnik → Doppler tracking → US Navy Transit (1960) → Timation (broadcast time for ranging) → GPS launched 1973.

# Part 2: How positioning works
1. Each satellite sends a specially coded message.
2. The receiver measures the signal's travel time.
3. Distance = travel time × speed of light.
4. With at least 4 satellites, the receiver computes its location anywhere on Earth.

![Positioning flow](images/02_positioning.png)

- 1 satellite: you are somewhere on a sphere.
- 2 satellites: the intersection is a circle.
- 3 satellites: two points, and one is usually obviously wrong.
- 4th satellite: resolves position and the receiver's clock error (satellites have atomic clocks, your receiver does not).

**Key tip:** tracking more than 4 satellites improves accuracy, because the receiver can pick the best ones. Minimum is 4, more is better.

# Part 3: What is inside each signal?
- **Identification code:** which satellite is transmitting.
- **Time of transmission.**
- **Orbit (ephemeris):** where the satellite is.
- **Status and health.**

So one message holds identity, satellite position and time.

# Part 4: Four sources of error
| Error | Simple explanation | Fix |
|---|---|---|
| Receiver and antenna | Interference from electronics in the device; cheap hardware is worse | Better antenna and receiver |
| Satellite | Satellite clock timing is not perfect | Control segment corrects orbits and clocks |
| Atmosphere | Signal slows through the ionosphere and troposphere | Models and multi-frequency receivers |
| Multipath | Signal bounces off buildings and walls and arrives late | Clear sky view, good antenna |

Keep a clear view of the sky. In a tunnel or between tall buildings GNSS may fail completely, and you need another positioning method.

# Part 5: Inside the receiver (video takeaways)
Videos: [Building a GPS receiver from scratch, Part 6: Tracking](https://youtube.com/watch?v=9PlMPWeZQCg) and [How GPS Receivers Work](https://youtube.com/watch?v=tMyg5haK0yo)

![Receiver stages](images/03_receiver.png)

1. **Acquisition:** search for satellite signals and find which are visible.
2. **Tracking:** follow each signal continuously. Doppler shift matters, since satellite motion changes the frequency slightly.
3. **Code phase:** reproduce the satellite's code and align it with the incoming signal.
4. **Decode:** read the message bits, get orbit and time, compute position.

**Project link:** jamming drowns the signal so tracking fails; spoofing feeds fake aligned signals that the tracker locks onto.

# Part 6: Jamming vs spoofing
| | Jamming | Spoofing |
|---|---|---|
| Attacker does | Floods the frequency with noise | Sends fake valid-looking signals |
| Receiver experience | Loses lock, no position | Computes a wrong position confidently |
| Detection | Usually easier (power rises, C/N0 drops) | Harder, the signal looks valid |
| Attack stage | Acquisition and tracking | Tracking (fake lock) |

GNSS signals arrive extremely weak, so a nearby transmitter on the same band can swamp them. Antennas that reject the jammer's direction, filtering and motion sensors help. Jamming is illegal in India; report suspected interference to the Wireless Monitoring Organisation.

# Part 7: Spoofing in detail

**Paper:** [Psiaki and Humphreys, *GNSS Spoofing and Detection*](https://radionavlab.ae.utexas.edu/images/stories/files/papers/gnss_spoofing_detection.pdf)

## Introduction
**What spoofing is.** Someone broadcasts fake satellite signals so your receiver calculates the wrong position, the wrong time, or both. In controlled tests, a hovering drone was sent into a dive and a yacht was steered off course.

**The old defense.** RAIM checks whether the distances to 5 or more satellites agree. It catches a clumsy faker, but not one who makes all the fake distances tell the same false story.

**The sneaky attack.** The spoofer is also a receiver, so it knows what the real signals look like.

![The four-step takeover](images/04_takeover.png)

The receiver never loses lock, so nothing seems wrong. A good spoofer does not break your lock, it gently borrows it.

**Why care.** Planes, ships, cell towers, power grids and trading systems rely on GPS for position or time. An attack platform can cost under $5k. Iran claimed to have spoofed a CIA drone in 2011, but the paper says no malicious attack of the sophisticated kind had been confirmed.

## The three signal equations
**Real signal:** `y(t) = Re{ Σ Ai · Di[t − τi(t)] · Ci[t − τi(t)] · e^(j[ωc·t − φi(t)]) }`

| Symbol | Meaning | Think of it as |
|---|---|---|
| Ai | amplitude | how loud it is |
| Ci | spreading code | the satellite's ID pattern |
| Di | data bits | the message, such as orbit and clock information |
| τi | code phase | delay, which gives distance |
| ωc | carrier frequency | the radio channel |
| φi | carrier phase | where the wave is in its cycle |

Σ adds up all the satellites, and Re means take the real part.

**Fake signal:** the same shape, with "s" for spoofed. The code Ci must be the same, or the receiver will not accept it. The message is the spoofer's best estimate. Loudness, delay and phase can differ.

**What the antenna gets:** real + fake + ν. The letter ν (nu) is noise, the random hiss, and a spoofer can add some too. Real and fake are added because both sets of radio waves are in the air together, like two people talking in the same voice. So the fake must overpower or cancel the real signal, and their mixing can give it away.

A 1 microsecond change in delay is about 300 metres.

## Self-consistent spoofer
All the fake signals tell the same story. Every delay is adjusted together, as if you really were at the fake place, so RAIM stays quiet. Code delay and carrier phase also change in step.

| Method | How it works | Catch |
|---|---|---|
| Jam, then lure | Make the receiver lose lock, then offer a much stronger fake | Jamming is noticeable |
| Gentle takeover | Sit on the real signal, raise power, drag away | Harder, but sneakier |

The gentle way needs the spoofer to receive the real signals and know where you are relative to it. While the peaks overlap, the two carriers can beat and make strength wobble, so the spoofer may hold the fake phase steady against the real one at first.

Such spoofers have been built by Humphreys' group and by Italian researchers. Live broadcasting is restricted, so testing uses official permission, low power in international waters, or a cable into the receiver.

A bad liar changes one detail. A good liar changes the whole story.

## Meaconing and SCER
Some signal parts, like the encrypted military code, cannot be predicted.

**Meaconing** records and rebroadcasts the real signals, like replaying a message in a language you do not speak. It is always late. With one antenna, your position becomes that of the spoofer's receiving antenna and your clock reads slightly behind. With many antennas it can delay each satellite separately, but every delay stays positive.

**SCER** (Security Code Estimation and Replay) guesses unknown bits or chips as they arrive. Early guesses may be wrong; waiting improves them but adds delay. Slow data bits are easier than fast code chips, which need more antenna gain and processing. It need not be perfect: if it is right clearly more than half the time, more power can make up for errors.

Meaconing is an echo. SCER is finishing your sentence while you say it.

## Advanced spoofing
- **Nulling:** send the fake plus a negative copy of the real signal (phase shifted 180°), like noise cancelling. No second peak remains, but matching must be very precise.
- **Antenna motion:** track how your antenna moves and copy the effect on the signals.
- **Several transmitters:** fake different arrival directions. Expensive, and often practical only with a cooperative victim.
- **Patience:** move slowly. In one yacht test the fake track passed 900 knots and went 23 km below sea level. The yacht could only do 16 knots, so the crew noticed.

Hiding more clues costs the attacker more.

**Why nulling is so hard, in simple terms:** picture two identical ripples on water. If one goes up exactly when the other goes down, the water stays flat. If the timing or height is slightly off, some ripple is left over. GPS waves repeat more than a billion times a second (about 1.575 GHz for the civilian L1 signal), and one wave is only about 19 cm long, so a few centimetres of error already matters.

## Cooperative victim
Ravi, a fisherman, wants to fish in a protected area. He feeds a fake signal into his own tracker so it says he is in allowed waters. Ravi is the cooperative victim; the government that trusts the record is the one cheated.

He can measure where his antenna is, cover it to block real satellites, or inject signals into its cable. The defense is a tamper-resistant antenna and cable.

## Defenses with one antenna
Look for differences between fake and real signals, or for the two disturbing each other. Most work is on detection; recovery is much less studied.

1. **Sudden jumps** in loudness, phase or delay.
2. **Power monitoring:** a rise of more than 1 or 2 dB is a warning.
3. **Peak shape:** during drag-off the neat rounded triangle distorts. Reflections look similar, and a very strong fake hides the effect.
4. **Searching for a twin:** look for a second copy of each signal. It works after drag-off but needs much processing.

If the spoofer whispers, distortion can give it away. If it shouts, the power check can.

**Example of peak distortion:** imagine one clear shadow of a hand. Bring a second hand slightly to the side and the shadow's edge looks odd. Once the hands are far apart, you just see two separate shadows. That is why distortion is mainly visible during the drag-off.

## Encryption defenses
- **Fully secret code:** strong, but sharing keys is hard.
- **Cross-check of military code:** record the unreadable code with its noise and compare with a trusted receiver's recording. A match means genuine.
- **Delayed key:** record secret pieces now and check them when the key arrives.
- **Digital signature (NMA):** the satellite signs with a private key; you check with the public key.

The last two need satellite changes and take seconds to minutes. SCER shows shaky guesses at bit starts, and meaconing needs timing checks because it replays real signatures. Galileo's version, OSNMA, is now in service.

**Why "unpredictable" matters:** a faker can copy anything it already knows in advance. If part of the signal is a surprise until it is sent, the faker must either guess it or wait to hear it, and both leave traces.

**Signature example:** think of a wax seal that only one person can make but everyone can recognise. Seeing the seal tells you who made the message. It does not tell you when it reached you, which is why a replayed message still needs a timing check.

## Drift monitoring
A receiver clock drifts in a fairly predictable way, and a motion sensor (IMU) feels real movement. Changes that are too fast are suspicious. A patient spoofer may slip through. Replayed signals arrive late, so switching to them makes time or position jump. It is like a friend being at home and, one minute later, in Delhi.

**Example:** your phone says you were on one side of the city, and two seconds later on the other. No car can do that, so either the reading is faulty or someone is interfering. The alarm says "do not trust this", but it does not by itself tell you where you really are.

## Direction defenses
![Signal directions](images/05_directions.png)

Real satellites are spread across the sky; a simple spoofer uses one direction. Carrier phase compared between antennas shows direction, to about 3° with antennas 10 cm apart. A single moving antenna, aircraft motion with an IMU, or a special patch antenna can also help. Several transmitters are harder to catch. It is like friends calling your name: if every voice comes from one corner, one person is doing impressions.

## Combined defenses
- **Power + peak shape + drift:** loud is caught by power, quiet by distortion, fast by drift. A slow drag-off also gives more time to detect.
- **NMA + bit checks + IMU + clock:** being late is caught by the clock; hurrying leaves shaky bits.

## Which defense stops which attack
The paper compares 13 defenses with 13 attacks, rated high, medium or low detection.

| Defense | Result |
|---|---|
| D1: basic RAIM | Low against all 13 |
| D3: peak distortion | At least medium against the 5 cheapest attacks |
| D5: power, distortion, drift | High against most, medium against nulling |
| D9: NMA, bit checks, power, drift | High against most, medium against A1, A5, A11 |
| D10: multiple antennas | High against A1 to A8, medium against A9 to A13 |

A low-cost receiver could start with D3 and add D7 (NMA with SCER detection). D9 and D10 together give high detection for every attack except A11, which is medium.

**How to read the ratings:** high means the attack will probably be noticed, medium means it depends on the situation, and low means it will probably slip through. A rating is not a promise.

**Choosing in real life:** a cheap tracker cannot afford several antennas, so it leans on software checks. A ship or aircraft with extra equipment can compare antennas and motion sensors, because a wrong position there is far more dangerous.

## What to do, and conclusion
![Layered defense ladder](images/06_layers.png)

When written, civilian receivers on sale had no spoofing defenses. Begin with power, clock drift and jump checks; then peak distortion and twin searches; then NMA; and use IMUs or multiple antennas where available. A very rich attacker could still beat most defenses.

**Detection is not recovery.** A smoke alarm tells you there is a fire but does not put it out. After an alarm, the user should stop trusting the position and use another source, such as a compass, radar, landmarks or motion sensors. Recovery is especially hopeless if the real signals have been nulled or drowned out.

Current receivers can be spoofed, practical defenses exist, recovery needs more research, and manufacturers should start adding protection.

**Note:** the paper is from about 2015–16. Spoofing has since been widely reported, so check recent sources.


# Part 8: Glossary
| Term | Meaning |
|---|---|
| Trilateration | Finding position from distances to known points |
| Constellation | The group of satellites of one system |
| Ephemeris | Satellite orbit data |
| C/N0 | Signal quality: carrier power compared with noise |
| Doppler shift | Frequency change caused by motion |
| Acquisition / Tracking | Finding a signal / following it continuously |
| dBm | Power unit; GNSS signals arrive at about −130 dBm |
| Pseudorange | Measured distance that includes clock error |
| RAIM | Consistency check between satellite distances |
| Lock | Continuing to follow a signal |
| IMU | Motion sensor |

# Resource map
| Topic | Resource |
|---|---|
| Definition, segments, constellations, history | NovAtel intro |
| Positioning, 4-satellite rule, errors | Trimble GPS 101 |
| Acquisition and tracking | YouTube receiver videos |
| Spoofing attacks and detection | Psiaki and Humphreys paper |
