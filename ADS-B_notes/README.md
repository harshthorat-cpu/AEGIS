# ADS-B made easy: notes for beginners

Based on *The 1090 Megahertz Riddle* by Junzi Sun (TU Delft, 2021, CC BY-NC-SA 4.0), rewritten in simple words.

## 1. What is ADS-B?

ADS-B means **Automatic Dependent Surveillance-Broadcast**.

- **Automatic:** no pilot or controller has to press anything.
- **Dependent:** it uses information from the plane’s other systems, such as satellite navigation.
- **Surveillance:** it helps others keep track of the plane.
- **Broadcast:** the plane sends it to anyone who is listening, on **1090 MHz**.

![Satellites give the aircraft its position, and the aircraft broadcasts it](images/01-how-adsb-works.png)

**Why do we need it?** Ordinary radar finds a plane by sending out signals and waiting for something to come back. With ADS-B, the plane works out its own position and tells everyone. Controllers get frequent updates, and nearby planes can also hear them.

**A daily-life picture:** it is like sharing your live location with friends, except the plane shares it with anyone who has a suitable receiver. The message is not secret (not encrypted), which is why hobbyists can receive it.

## 2. The message at a glance

One message is **112 bits**, usually written as **28 hex characters**.

![Parts of a 112-bit message](images/02-message-structure.png)

| Part | Meaning |
| --- | --- |
| DF, Downlink Format | Kind of message. ADS-B from a transponder is 17. DF 18 is from equipment that radar cannot question. |
| CA, Capability | What the transponder can do. 4 is on the ground, 5 is airborne, 6 is either. |
| ICAO address | The ID of the plane’s transponder. |
| ME, Message | The actual information. |
| PI, Parity | Error check. |

Example: `8D 4840D6 202CC371C32CE0 576098`

`8D` is `10001 101` in binary, so DF = 17 and CA = 5. The ICAO address is `4840D6`.

**Think of a parcel.** DF says what type of parcel it is. CA describes the sender’s equipment. The ICAO address is the sender’s ID. ME is what is inside the box. PI is the seal that shows whether it was damaged. The receiver always checks DF first, because it decides how the rest must be read.

## 3. Type Code: what is the news?

The first 5 bits of ME are the **Type Code (TC)**.

| TC | Information |
| --- | --- |
| 1–4 | Name (callsign) and category |
| 5–8 | Position on the ground |
| 9–18 | Position in the air, height from air pressure |
| 19 | Speed in the air |
| 20–22 | Position in the air, height from satellites |
| 23–27 | Reserved |
| 28 | Aircraft status, such as emergency |
| 29 | Target state, such as selected altitude |
| 31 | Operation status |

**Why is the Type Code needed?** The ME part is always 56 bits, but it can hold very different news. The Type Code tells the receiver which rulebook to use. The same bits can mean a name in one message and a position in another.

For example, ME starts with `00100`. That is the number 4, so the receiver reads the remaining bits as a name.

## 4. Name and category (TC 1–4)

The **callsign** is up to 8 characters of 6 bits each. 1–26 mean A–Z, 48–57 mean 0–9 and 32 is a space. The example above reads **KLM1023**.

The **category** comes from the TC together with a 3-bit CA inside ME. This is not the same CA as the transponder capability. For instance, TC 4 with CA 5 is a heavy aircraft, and TC 4 with CA 7 is a helicopter.

**How the name is read, step by step:**

1. Skip the first 8 bits of ME (Type Code and category).
2. Cut the other 48 bits into 8 groups of 6.
3. Turn each group into a number. For example, `001011` is 11.
4. Turn the number into a character. The 11th letter is **K**.
5. Repeat for the rest to get **KLM1023**.

## 5. Position in the air (TC 9–18 and 20–22)

It carries latitude, longitude and altitude. The location is shortened using **CPR** (Compact Position Reporting). The plane alternates between **even** and **odd** messages.

![Even and odd messages combine into a position](images/03-even-odd-position.png)

- **Two messages (even + odd):** finds the position with no earlier knowledge.
- **One message:** works if you know a recent position within 180 nautical miles.

For pressure altitude in 25 ft steps: `altitude = 25 × N − 1000` feet. In the book’s example, N = 1560 gives **38,000 ft**.

**Latitude and longitude** are two numbers that point to a place on Earth. Latitude says how far north or south it is. Longitude says how far east or west.

**How does the receiver know even from odd?** One bit inside the message is set to 0 for even and 1 for odd. The two messages used together should be close in time, because the plane keeps moving.

## 6. Position on the ground (TC 5–8)

Used while the plane is on the ground. It carries position, **movement** (ground speed) and **track** (direction of travel). There is no altitude. Decoding the position needs a reference, such as the airport’s location.

**Why a separate ground message?** At an airport, planes move slowly and close together. So the ground message gives finer position detail, along with how fast the plane is rolling and which way it is moving. This helps to follow planes on runways and taxiways.

## 7. Speed in the air (TC 19)

It carries speed, direction and climb or descent rate.

- **Subtypes 1 and 2:** speed over the ground, sent as east–west and north–south parts.
- **Subtypes 3 and 4:** speed through the air and compass heading. These are used when position from satellites is not available.
- Subtypes 2 and 4 are meant for supersonic aircraft.

Example: `8D485020994409940838175B284F` means about **159 knots**, direction **183°**, descending at **832 ft/min**.

**Ground speed and air speed are different.** Ground speed is how fast the plane moves over the land. Air speed is how fast it moves through the air around it. Wind makes them differ, like walking on a moving walkway.

## 8. Operation status and versions (TC 31)

This message describes the plane’s equipment and data quality.

| Version | Main idea |
| --- | --- |
| 0 | First edition. It normally sends no TC 31. |
| 1 | Added TC 28 and TC 31 and new quality scores. |
| 2 | Made the quality scores more detailed. |

**Why do versions matter?** Planes are not all fitted with the same equipment. A receiver must know which edition a plane follows, or it may read some bits wrongly.

## 9. Can we trust the data?

| Short name | Question it answers |
| --- | --- |
| NUC (version 0) | How uncertain is the position or speed? |
| NAC (versions 1 and 2) | How accurate is it? |
| NIC (versions 1 and 2) | Within what limit can the position be relied on? |
| SIL (versions 1 and 2) | How likely is it to go past that limit? |

**Simple example:** your phone’s map shows a blue dot with a circle around it. A small circle means the position is good. A big circle means it is less certain. These values tell the receiver something similar about the plane’s data.

## 10. Error check (PI)

The last 24 bits use a method called **CRC**. The receiver runs the check on the message. A leftover of zero means it passes; anything else means it was damaged.

**Why is it needed?** Radio signals can be disturbed, for example when two planes send at the same moment. Even one flipped bit could change a number. A message that fails the check should not be trusted as it is.

## 11. How often is it sent in the air?

| Message | Usual rate |
| --- | --- |
| Position | 2 times per second |
| Speed | 2 times per second |
| Name | Once every 5 seconds |

## 12. Detailed walkthroughs

These go step by step through the harder ideas above.

### Hex and binary

A **bit** is a 0 or a 1. One **hex** character (0–9, A–F) is a short way to write 4 bits.

![Byte 8D split into DF and CA](images/04-hex-to-binary.png)

So to read a message: turn hex into bits, cut the bits into the parts, then turn each part into a number.

### Why radar is different from ADS-B

![Radar reply compared with ADS-B](images/05-radar-vs-adsb.png)

### Why position needs even and odd messages

The Earth is divided into zones, like rows of boxes on a map. A message says where the plane is **inside a box**, but not **which box**. Many places fit that clue.

The even and odd messages use boxes of slightly different sizes. Usually only one nearby combination agrees with both clues, and that tells the receiver which box it is.

Example: the message `8D40621D58C382D690C8AC2863A7`, paired with its odd partner, gives latitude **52.2572**, longitude **3.9194** and altitude **38,000 ft**.

The receiver should still check that the answer is sensible. A position far outside its radio range is wrong and should be thrown away.

### Reading a ground message

In the book’s example, the movement value is 41, which means **17 knots**. The track value is 33:

`33 × 360 ÷ 128 = 92.8°`, which is roughly due east.

### Reading a speed message

The example from section 7 says the plane is moving **8 knots west** and **159 knots south**. Combine them like the two sides of a right triangle:

![Westward and southward speed combined](images/06-velocity.png)

The long side is about **159 knots**, heading just past due south (183°).

## 13. How can someone receive these messages?

![Antenna, receiver and computer](images/07-receiver.png)

- **Antenna:** tuned near 1090 MHz. A simple quarter-wave one has a main rod about 6.9 cm long.
- **Receiver:** a low-cost software-defined radio such as an RTL-SDR.
- **Software:** dump1090 or pyModeS turns the signals into readable information.

The signal travels roughly in a straight line, so buildings, hills and the curve of the Earth limit the range.

## 14. Word list

| Word | Easy meaning |
| --- | --- |
| Transponder | The plane’s radio that sends these messages |
| Squitter | A message sent without being asked |
| Callsign | The name used for a flight |
| Squawk | A 4-digit code given by air traffic control |
| Payload | The useful content of a message |
| Decode | Turn raw bits into readable information |
| Knot | A speed of one nautical mile per hour, about 1.85 km/h |
| GNSS | Satellite navigation, such as GPS |


## Credit and licence

Adapted from *The 1090 Megahertz Riddle* by Junzi Sun (TU Delft). These notes are simplified and the diagrams are newly drawn. Shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).
