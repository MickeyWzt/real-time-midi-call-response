"""Check a busy lead once more before its sound can reach the device.

The motor proposal is one block ahead of the physical string. An isolated
attack can stay provisional until the last causal input frame. This uses
the existing 04 role model and never waits for another playback block.
"""
from __future__ import annotations
from collections import deque
from fy.ear import SR,BLOCK


class LastBlock:
    def __init__(self):
        self.pending=None
        self.checked=0
        self.cancelled=0
        self.recent=deque(maxlen=32)

    def offer(self,player,proposed):
        if not proposed or not player.log or player.playing!='lead' or len(player.due)!=1:
            return
        event=player.log[-1]
        n=player.due[0]
        if (not event.get('busy') or event.get('peer',0)<3 or event.get('handoff')
                or event.get('recall') or event.get('caution') or len(event['notes'])!=1
                or n.kind not in ('pick','vibrato','staccato') or player.queue):
            return
        remaining=round(n.time*SR)-player.output.cursor
        if not BLOCK<=remaining<2*BLOCK:return
        self.pending=(n,player.log.pop())
        player.due=[]
        player.realized-=1

    def commit(self,player,now,db):
        if self.pending is None:return
        n,event=self.pending
        self.pending=None
        self.checked+=1
        # Reuse the existing cue's strong support region and noise floor.
        # A pause, handoff, legato continuation or uncertain cue never
        # cancels a note on its own.
        active=db>max(-60.,player.peak-20.)
        if active and player.cue.value<.30:
            self.cancelled+=1
            self.recent.append(dict(time=round(n.time-.04,6),checked=round(now-.04,6),
                 pitch=int(n.pitch),old=event['fast'],fast=round(player.cue.value,5),
                 level=round(float(db),2)))
            player.last_audible=None
            player.fingers.clear()
            player.cut+=1
            if event['technique']!='pick':player.ornaments-=1
            return
        player.log.append(event)
        player.output.add(n)
        player.realized+=1
        if player.record is not None:
            player.record.append(('lead',player.output.history[n.string]))
