# Speed of the 1214 build, every cell

Written by `tools/speed_tables.py` from the bench file; do not edit by hand.

Conditions: DeepSeek-V4.1-Flash-1214 on twelve V100-SXM2 32 GB, 28 December 2026. Eight cards at 185 W and four at 200 W. Memory at 1,053 MHz on eight and 877.5 MHz on four. Greedy, thinking off, cold prompts, 1,024 output tokens. One to four chats up to 128K ran three times, the other eight cases twice; the figures are medians.

Columns: *writing* is a request's own output tokens over the time from its first to its last token; *sum* adds those rates over the requests of a cell; *reading* is all prompt tokens of the cell over the time to the last first token; *first tokens* run from the first request's to the last request's; *in turn*: the requests of this cell were read one after another and never all wrote at the same time, so it has no sum.

## One request

| Context | Code: writing, tok/s | Prose: writing, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First token |
|---|---:|---:|---:|---:|---:|
| 1K | 326.1 | 178.3 | 3,449 | 3,515 | 0.3 s |
| 8K | 372.8 | 179.1 | 8,340 | 8,343 | 1.0 s |
| 32K | 341.2 | 173.4 | 12,032 | 11,570 | 2.7 to 2.8 s |
| 64K | 370.7 | 176.4 | 13,584 | 13,552 | 4.8 s |
| 128K | 340.2 | 191.4 | 14,577 | 14,443 | 9.0 to 9.1 s |
| 256K | 305.6 | 183.3 | 14,483 | 14,360 | 18.1 to 18.3 s |

## 1K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 326.1 | 326 | 178.3 | 178 | 3,449 | 3,515 | 0.3 s |
| 2 | 295.4 to 320.6 | 616 | 168.1 to 176.1 | 344 | 3,284 | 3,228 | 0.4 to 0.6 s |
| 3 | 233.8 to 265.3 | 749 | 133.3 to 144.6 | 418 | 3,458 | 3,166 | 0.3 to 1.0 s |
| 4 | 103.2 to 115.3 | 435 | 60.6 to 62.8 | 247 | 2,492 | 3,119 | 0.4 to 1.6 s |
| 8 | 55.2 to 59.9 | 457 | 31.2 to 32.0 | 251 | 2,472 | 3,736 | 0.4 to 3.3 s |

## 8K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 372.8 | 373 | 179.1 | 179 | 8,340 | 8,343 | 1.0 s |
| 2 | 288.5 to 363.5 | 652 | 172.1 to 176.2 | 348 | 7,028 | 8,590 | 1.2 to 2.3 s |
| 3 | 280.5 to 306.7 | 876 | 139.9 to 147.4 | 428 | 9,300 | 9,294 | 2.3 to 2.6 s |
| 4 | 133.6 to 182.6 | 615 | 62.1 to 71.4 | 264 | 7,121 | 7,303 | 1.1 to 4.6 s |
| 8 | in turn | - | 33.6 to 42.0 | 288 | 4,757 | 4,943 | 1.0 to 13.8 s |

## 32K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 341.2 | 341 | 173.4 | 173 | 12,032 | 11,570 | 2.7 to 2.8 s |
| 2 | 284.6 to 332.4 | 618 | 154.7 to 169.3 | 324 | 10,807 | 10,720 | 5.1 to 6.1 s |
| 3 | 209.6 to 294.2 | 770 | 120.3 to 145.9 | 404 | 10,535 | 10,522 | 6.8 to 9.3 s |
| 4 | 128.0 to 179.9 | 618 | 60.9 to 71.1 | 266 | 10,228 | 10,280 | 8.5 to 12.8 s |
| 8 | in turn | - | 34.7 to 44.1 | 300 | 9,161 | 8,975 | 13.9 to 29.2 s |

## 64K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 370.7 | 371 | 176.4 | 176 | 13,584 | 13,552 | 4.8 s |
| 2 | 303.7 to 362.9 | 667 | 156.6 to 172.2 | 329 | 11,150 | 11,062 | 10.8 to 11.8 s |
| 3 | 220.4 to 322.6 | 829 | 121.0 to 149.0 | 410 | 10,968 | 10,950 | 15.3 to 17.9 s |
| 4 | 137.2 to 202.6 | 681 | 61.4 to 72.7 | 270 | 10,824 | 10,780 | 19.8 to 24.3 s |

## 128K tokens a request

| Requests | Code: each, tok/s | Code: sum, tok/s | Prose: each, tok/s | Prose: sum, tok/s | Code: reading, tok/s | Prose: reading, tok/s | First tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 340.2 | 340 | 191.4 | 191 | 14,577 | 14,443 | 9.0 to 9.1 s |
| 2 | 277.3 to 331.6 | 609 | 167.3 to 187.1 | 354 | 11,208 | 11,166 | 22.3 to 23.5 s |
| 3 | 201.1 to 292.1 | 752 | 126.9 to 160.8 | 437 | 11,172 | 11,111 | 32.4 to 35.4 s |
| 4 | 121.6 to 177.8 | 602 | 66.4 to 80.9 | 297 | 11,087 | 11,032 | 42.6 to 47.5 s |

## Before and after

**One chat**, Dec 27 -> Dec 28:

| Context | Reading, tok/s | Writing code, tok/s | Writing prose, tok/s | First token, code prompt |
|---|---:|---:|---:|---:|
| 1K | 3,182 -> 3,449 (+8.4 %) | 312 -> 326 (+4.5 %) | 169 -> 178 (+5.4 %) | 0.32 -> 0.30 s |
| 8K | 7,713 -> 8,340 (+8.1 %) | 356 -> 373 (+4.8 %) | 169 -> 179 (+6.0 %) | 1.06 -> 0.98 s |
| 32K | 10,186 -> 12,032 (+18.1 %) | 326 -> 341 (+4.7 %) | 164 -> 173 (+5.7 %) | 3.22 -> 2.72 s |
| 64K | 10,537 -> 13,584 (+28.9 %) | 355 -> 371 (+4.3 %) | 166 -> 176 (+6.0 %) | 6.22 -> 4.83 s |
| 128K | 10,652 -> 14,577 (+36.8 %) | 330 -> 340 (+3.2 %) | 182 -> 191 (+5.2 %) | 12.30 -> 8.99 s |
| 256K | 10,300 -> 14,483 (+40.6 %) | 293 -> 306 (+4.4 %) | 174 -> 183 (+5.3 %) | 25.45 -> 18.10 s |

**Several chats at once, 128K tokens each**:

| Chats | Code: sum, tok/s | Prose: sum, tok/s | Last first token |
|---|---:|---:|---:|
| 1 | 330 -> 340 (+3.2 %) | 182 -> 191 (+5.2 %) | 12.3 -> 9.1 s |
| 2 | 586 -> 609 (+3.9 %) | 336 -> 354 (+5.4 %) | 24.8 -> 23.5 s |
| 3 | 727 -> 752 (+3.4 %) | 423 -> 437 (+3.4 %) | 37.3 -> 35.4 s |
| 4 | 594 -> 602 (+1.3 %) | 290 -> 297 (+2.5 %) | 50.0 -> 47.5 s |

## Observed ranges across the runs

Each row covers one prompt type, length and request count. One to four chats up to 128K ran three times, the other eight cases twice. First-token times include every request. A sum requires at least one second of shared writing in every run.

|Text|Tokens|Requests|Runs|Reading tok/s|Writing sum tok/s|First token (s)|
|---|---:|---:|---:|---:|---:|---:|
|code|1024|1|3|3334.8 to 3469|326 to 326.7|0.295 to 0.307|
|prose|1024|1|3|3482.4 to 3634.9|178.1 to 178.8|0.282 to 0.294|
|code|8192|1|3|8328.6 to 8352|372.6 to 374|0.981 to 0.984|
|prose|8192|1|3|8288.8 to 8399.5|179 to 179.4|0.975 to 0.988|
|code|32768|1|3|11946.6 to 12038.9|340.7 to 341.5|2.722 to 2.743|
|prose|32768|1|3|11560.4 to 11667.8|173 to 173.4|2.808 to 2.834|
|code|65536|1|3|13481.3 to 13588|369.7 to 372|4.823 to 4.861|
|prose|65536|1|3|13522.8 to 13565.4|176.1 to 176.7|4.831 to 4.846|
|code|131072|1|3|14547.3 to 14634|338.3 to 340.6|8.957 to 9.01|
|prose|131072|1|3|14418.3 to 14457.5|191.3 to 191.7|9.066 to 9.091|
|code|262144|1|2|14459 to 14506.9|304.6 to 306.6|18.07 to 18.13|
|prose|262144|1|2|14358.8 to 14361.4|183.2 to 183.5|18.253 to 18.257|
|code|1024|2|3|3208.4 to 4012.3|615.5 to 621.2|0.296 to 0.638|
|prose|1024|2|3|3217.9 to 3469.4|343.1 to 344.5|0.335 to 0.636|
|code|8192|2|3|7015 to 8768.1|649.8 to 716.5|1.157 to 2.335|
|prose|8192|2|3|7650.2 to 8997.4|336.3 to 348.7|1.211 to 2.142|
|code|32768|2|3|10788.2 to 11118.3|616 to 649.7|5.104 to 6.075|
|prose|32768|2|3|10710.3 to 10762.8|323.6 to 324.5|5.148 to 6.119|
|code|65536|2|3|11136.7 to 11165.6|664.5 to 666.8|10.742 to 11.763|
|prose|65536|2|3|11035.2 to 11094.7|328.7 to 329.9|10.843 to 11.878|
|code|131072|2|3|10912.8 to 11277.4|603.2 to 609.4|22.2 to 24.022|
|prose|131072|2|3|11123.6 to 11171|354.3 to 355|22.407 to 23.554|
|code|1024|3|3|3442.3 to 3531.3|747.5 to 783.5|0.331 to 0.892|
|prose|1024|3|3|3059.8 to 3252.3|416.1 to 422.3|0.346 to 1.004|
|code|8192|3|3|7842.2 to 9301.2|813.4 to 885.5|1.044 to 3.133|
|prose|8192|3|3|7511.5 to 9324.9|411.2 to 433.6|1.22 to 3.272|
|code|32768|3|3|10503.9 to 11184.3|767.3 to 810.9|6.801 to 9.352|
|prose|32768|3|3|10485.4 to 10529.1|402.5 to 407.1|6.86 to 9.368|
|code|65536|3|3|10823.3 to 10997.4|821.8 to 833.2|15.267 to 18.152|
|prose|65536|3|3|10937.9 to 10957.3|409.4 to 412.9|15.375 to 17.968|
|code|131072|3|3|11158.3 to 11182.6|747.9 to 752.9|32.408 to 35.214|
|prose|131072|3|3|11095.6 to 11126.2|434.7 to 439.6|32.616 to 35.439|
|code|1024|4|3|2455.6 to 2849.8|433.8 to 442.6|0.355 to 1.668|
|prose|1024|4|3|2742.8 to 3241.4|244.9 to 247.5|0.391 to 1.493|
|code|8192|4|3|7115.4 to 8412.7|510.4 to 615.7|1.068 to 4.602|
|prose|8192|4|3|7220.6 to 8375.6|248 to 264.8|1.049 to 4.537|
|code|32768|4|3|10181.3 to 10240.6|617.7 to 620.3|8.507 to 12.863|
|prose|32768|4|3|10251.5 to 10746.7|238.4 to 266.1|8.574 to 12.775|
|code|65536|4|3|10685.4 to 10823.9|681.4 to 682.8|19.759 to 24.533|
|prose|65536|4|3|10765.2 to 10813.7|269.9 to 270.4|19.894 to 24.331|
|code|131072|4|3|11076 to 11092.9|600.2 to 603.7|42.573 to 47.293|
|prose|131072|4|3|11026.1 to 11036.7|296.6 to 297|42.91 to 47.511|
|code|1024|8|2|2459 to 2484.7|454.5 to 459|0.492 to 3.331|
|prose|1024|8|2|3719.1 to 3752.2|251.3 to 251.4|0.369 to 2.201|
|code|8192|8|2|4749.8 to 4764.4|in turn|1.034 to 13.795|
|prose|8192|8|2|4934.6 to 4952|288.1 to 288.2|1.076 to 13.276|
|code|32768|8|2|9075.8 to 9245.9|in turn|13.881 to 28.859|
|prose|32768|8|2|8968.6 to 8981.9|299.5 to 299.8|13.959 to 29.212|

## Writing while another chat reads 128,000 tokens

|Writers|Release|Runs|Read (s)|Writing, sum (tok/s)|Longest pause (ms)|
|---:|---|---:|---:|---:|---:|
|1|Dec 27|3|14.2 to 14.37|71.4 to 72.2|61 to 149|
|1|Dec 28|2|13.46 to 13.57|76.4 to 76.5|60 to 133|
|2|Dec 27|3|16.68 to 16.82|195.3 to 198|68 to 148|
|2|Dec 28|2|15.87 to 15.99|206.8 to 208.8|61 to 152|
|3|Dec 27|3|20.78 to 21|206.2 to 208.6|73 to 79|
|3|Dec 28|2|19.82 to 20.07|214.9 to 218.5|65 to 70|
