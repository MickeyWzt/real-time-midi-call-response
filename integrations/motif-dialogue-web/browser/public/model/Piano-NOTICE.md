# Motif Dialogue piano research models

Play the three choices in the browser player at https://github.com/MickeyWzt/real-time-midi-call-response/tree/amt-models-v3/integrations/motif-dialogue-web/browser
Use the matching client revision for each graph. The original FP32 AMT checkpoint is external and is shared by all versions. Obtain amt-original.zip from https://github.com/MickeyWzt/real-time-midi-call-response/releases/tag/amt-models-v1 and extract original/pytorch_model.bin. Its SHA-256 is 45af5006d529a19af3654c729192c072f3aeb9e7e13e9eaf92c19bfd7c87e4d8.

The ONNX graph takes int32 scalar variant and int32 vector rows in addition to the AMT inputs. Variant 0 is the frozen original, 1 is jazz and 2 is CRD. The V9 graph also has a fourth row, variant 3 for CRD calls that round to at least 400 centiseconds. Load only one standalone PEFT adapter at a time on top of the original base model. Each has rank 8 and alpha 16. The browser also uses learned dynamics and pedal parameters from its source revision.

Music Dialogue Live adds 特调版 to the V9 choices. The Live graph uses variant 4 for short calls and variant 5 for calls that round to at least 400 centiseconds. These two additional adaptations of the piano CRD models share the same base checkpoint and noncommercial terms.

## Acknowledgements and terms

- Original checkpoint by John Thickstun, David Hall, Chris Donahue and Percy Liang, Apache 2.0. See LICENSE-Upstream-AMT.txt. The exported graph adds cached decoding, selectable low-rank updates and output row selection. https://huggingface.co/stanford-crfm/music-small-800k
- Jazz training used Essen folk tunes (see Essen-corpus-notice.txt) and the Weimar Jazz Database by the Jazzomat Research Project. Pfleiderer, Frieler, Abeßer, Zaddach and Burkhart (eds.), Inside the Jazzomat, 2017. https://jazzomat.hfm-weimar.de/dbformat/dboverview.html · https://opendatacommons.org/licenses/odbl/1-0/ · https://opendatacommons.org/licenses/dbcl/1-0/
- CRD uses multi-track exchanges annotated by Hu et al., AAAI 2024, https://github.com/hu-music/Call-Response and POP909 by Wang et al., ISMIR 2020, https://github.com/music-x-lab/POP909-Dataset.
- Piano adaptation also uses consecutive segments, key velocities and sustain controls from the training split of MAESTRO v3. Hawthorne et al., Enabling Factorized Piano Music Modeling and Generation with the MAESTRO Dataset, ICLR 2019. https://magenta.tensorflow.org/datasets/maestro
- For the MAESTRO-based adaptations (piano CRD updates and learned piano performance parameters), retain attribution and the CC BY-NC-SA 4.0 terms for noncommercial reuse and sharing of adaptations. https://creativecommons.org/licenses/by-nc-sa/4.0/ . Original upstream licenses remain in effect. No training recordings or source MIDI are included. No artist or dataset author endorses these results.
