"""Local opt-in music library. Store the player's dry input independently of exports."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager,closing
import datetime,io,json,os,sqlite3,sys,threading
from pathlib import Path
import numpy as np
import soundfile as sf
from .personal import Memory,observe

LIMIT=256*1024**2

def user_folder():
    if sys.platform=='darwin':base=Path.home()/'Library/Application Support'
    elif os.name=='nt':base=Path(os.getenv('LOCALAPPDATA',Path.home()/'AppData/Local'))
    else:base=Path(os.getenv('XDG_DATA_HOME',Path.home()/'.local/share'))
    return base/'Fuyin Guitar'

def name(text):
    if not isinstance(text,str) or not 1<=len(text.strip())<=32 or not text.isprintable():
        raise ValueError('乐手和吉他名称都需要填写，最多 32 个字。')
    return text.strip()

def pack(obj):
    return json.dumps(obj,ensure_ascii=False,allow_nan=False,default=float) if obj else None

class MusicBook:
    def __init__(self,folder=None,limit=LIMIT):
        self.path=(Path(folder) if folder else user_folder())/'music-v1.sqlite3'
        self.limit=limit
        self.owner=None
        self.memory=None
        self.note=''
        self.lock=threading.RLock()
        self.writer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='guitar-library')
        self.queue=threading.BoundedSemaphore(6)
        self.pending=0

    @contextmanager
    def db(self):
        try:
            self.path.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with closing(sqlite3.connect(self.path,timeout=2.0)) as db:
                db.row_factory=sqlite3.Row
                db.execute('PRAGMA foreign_keys=ON')
                db.executescript("""
                CREATE TABLE IF NOT EXISTS rigs(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,player TEXT NOT NULL,guitar TEXT NOT NULL,
                    learning INTEGER DEFAULT 1,imports INTEGER DEFAULT 0,keep INTEGER DEFAULT 1,
                    matching INTEGER DEFAULT 0,
                    UNIQUE(player,guitar));
                CREATE TABLE IF NOT EXISTS human(
                    id INTEGER PRIMARY KEY AUTOINCREMENT,rig INTEGER REFERENCES rigs(id) ON DELETE CASCADE,
                    stamp TEXT,title TEXT,seconds REAL,style TEXT,tone TEXT,reason TEXT,audio BLOB);
                CREATE INDEX IF NOT EXISTS human_rig_id ON human(rig,id);
                """)
                with db:yield db
        except sqlite3.IntegrityError as exc:
            raise ValueError('这位乐手已有同名吉他，请选择已有资料。') from exc
        except (OSError,sqlite3.Error) as exc:
            raise ValueError('个人库读写失败，请检查本机存储空间和目录权限。') from exc

    def _load(self,db,key):
        owner=db.execute("SELECT * FROM rigs WHERE id=?",(key,)).fetchone()
        if not owner:raise ValueError('没有找到这把吉他。')
        styles=db.execute("""SELECT style FROM human JOIN rigs ON human.rig=rigs.id
                WHERE player=? AND style IS NOT NULL ORDER BY human.id DESC LIMIT 64""",(owner['player'],))
        tones=db.execute("SELECT tone FROM human WHERE rig=? AND tone IS NOT NULL ORDER BY id DESC",(key,))
        evidence=[]
        seen=set()
        for row in tones:
            tone=json.loads(row[0])
            token=(tone.get('mirror') or {}).get('token')
            if token and token in seen:continue
            if token:seen.add(token)
            evidence.append(tone)
            if len(evidence)>=32:break
        memory=Memory(tuple(json.loads(r[0]) for r in styles),tuple(evidence),bool(owner['matching']))
        # Keep the status-reading thread from rebuilding the fit on the next poll.
        _=memory.reference
        self.memory=memory
        self.owner=dict(owner)

    def summary(self):
        return dict(rig=self.owner,stats=self.memory.describe() if self.memory else {},
                    pending=self.pending,note=self.note)

    def listing(self,page=0):
        page=max(0,min(100000,int(page)))
        if not self.path.exists():return dict(**self.summary(),rigs=[],items=[],used=0,limit=self.limit)
        with self.lock,self.db() as db:
            rigs=[dict(r) for r in db.execute("""SELECT rigs.id,player,guitar,count(human.id) AS total
                    FROM rigs LEFT JOIN human ON human.rig=rigs.id GROUP BY rigs.id ORDER BY player,guitar""")]
            used=db.execute("SELECT coalesce(sum(length(audio)),0) FROM human").fetchone()[0]
            items=[]
            if self.owner:
                for row in db.execute("""SELECT id,title,seconds,stamp,reason,tone,audio IS NOT NULL AS playable
                        FROM human WHERE rig=? ORDER BY id DESC LIMIT 50 OFFSET ?""",(self.owner['id'],page*50)):
                    item=dict(row)
                    raw=item.pop('tone')
                    item['paired']=bool(raw and json.loads(raw).get('mirror'))
                    item['compare']=bool(raw and item['playable'] and not item['paired'] and self.owner['learning'])
                    items.append(item)
            return dict(**self.summary(),rigs=rigs,items=items,used=used,limit=self.limit)

    def check(self,key):
        if not self.owner or self.owner['id']!=int(key):raise ValueError('资料已切换，请刷新个人库。')
        return int(key)

    def edit(self,opts):
        self.flush()
        action=opts.get('action')
        with self.lock,self.db() as db:
            key=int(opts.get('rig',0))
            if action=='create':
                key=db.execute("INSERT INTO rigs(player,guitar,matching) VALUES (?,?,1)",
                          (name(opts.get('player')),name(opts.get('guitar')))).lastrowid
            elif action!='select':
                self.check(key)
                if action=='settings':
                    db.execute("UPDATE rigs SET learning=?,imports=?,keep=?,matching=? WHERE id=?",
                                (opts['learning'] is True,opts['imports'] is True,opts['keep'] is True,
                                 opts.get('matching') is True,key))
                elif action=='forget':
                    db.execute("UPDATE human SET tone=NULL,reason='音色已重置' WHERE rig=?",(key,))
                elif action=='compare':
                    self._compare(db,key,int(opts['item']))
                elif action=='erase':
                    db.execute("DELETE FROM human WHERE id=? AND rig=?",(int(opts['item']),key))
                elif action=='delete':
                    db.execute("DELETE FROM rigs WHERE id=?",(key,))
                    key=0
                else:raise ValueError('无效的个人库操作。')
            if key:self._load(db,key)
            else:self.owner=self.memory=None
            self.note=''

    def _compare(self,db,key,item):
        # Allow explicit one-take upgrades of older local recordings. Don't resurrect
        # a forgotten tone, re-import a recording, or increment the player's style count.
        row=db.execute("SELECT audio,tone FROM human WHERE rig=? AND id=?",(key,item)).fetchone()
        if not row or not row[0] or not row[1] or not self.owner['learning']:
            raise ValueError('只能补做这把琴已收录且保有原声的音色对照。')
        tone=json.loads(row[1])
        if tone.get('mirror'):return
        from . import earmatch
        from .engine import transcribe,infer_profile,full_scale_fraction
        from .personal import compatible
        from .timefeel import feel_from
        x,s=sf.read(io.BytesIO(row[0]),dtype='float32')
        notes=transcribe(x,s,paths=False).notes
        if not notes:raise ValueError('没有足够清楚的琴声。')
        p=infer_profile(x,s,notes)
        measured=observe(x,s,notes,p,feel_from(notes),full_scale_fraction(x))
        if not measured['tone'] or not compatible(measured['tone'],tone):
            raise ValueError(measured['reason'] or '琴种或增益与旧记录不符。')
        mirror=earmatch.measure(x,s,notes,p)
        if not mirror:raise ValueError('有效的拨弦和延音不足，这段没有改动。')
        db.execute("UPDATE human SET tone=?,reason='' WHERE rig=? AND id=?",
                   (pack(dict(tone,mirror=mirror)),key,item))

    def read(self,key,item):
        with self.lock,self.db() as db:
            row=db.execute('SELECT audio,title FROM human WHERE id=? AND rig=?',
                           (int(item),self.check(key))).fetchone()
            if not row or not row[0]:raise ValueError('原声未保存或已删除。')
            x,s=sf.read(io.BytesIO(row[0]),dtype='float32')
            return x,s,row[1]

    def _store(self,key,title,x,s,row):
        with self.lock,self.db() as db:
            self.check(key)
            blob=None
            if self.owner['keep']:
                data=io.BytesIO()
                sf.write(data,x,s,format='FLAC',subtype='PCM_16')
                blob=data.getvalue()
            db.execute('BEGIN IMMEDIATE')
            used=db.execute("SELECT coalesce(sum(length(audio)),0) FROM human").fetchone()[0]
            message=''
            if blob and used+len(blob)>self.limit:
                blob=None
                message='原声空间已满，本次只存特征。'
            db.execute("INSERT INTO human(rig,stamp,title,seconds,style,tone,reason,audio) VALUES (?,?,?,?,?,?,?,?)",
               (key,datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),title[:96],round(len(x)/s,2),
                 pack(row['style']),pack(row['tone']),row['reason'],blob))
            db.commit()
            mirror=(row.get('tone') or {}).get('mirror')
            duplicate=mirror and any((t.get('mirror') or {}).get('token')==mirror['token'] for t in self.memory.tones)
            self._load(db,key)
            if row['reason']:status='音色未更新 · '+row['reason']
            elif mirror:
                count=self.memory.reference['rounds']
                status=('重复片段，音色只计一次' if duplicate else '已对照原琴')+' · '+str(count)+' 段'
            else:status='已记录习惯，原琴对照不足'
            self.note=message+status

    def save(self,title,x,s,row=None,*,background=False,locked=False,tone='auto',profile=None,events=None):
        """Use the unadapted input and measured profile. Never render on the audio callback."""
        if not self.owner or not self.owner['learning']:return
        key=self.owner['id']
        def work():
            try:
                data=row
                p,notes=profile,events
                if data is None:
                    from .engine import transcribe,infer_profile,full_scale_fraction
                    from .timefeel import feel_from
                    notes=transcribe(x,s,paths=False).notes
                    if not notes:return
                    p=infer_profile(x,s,notes,selection=tone)
                    data=observe(x,s,notes,p,feel_from(notes),full_scale_fraction(x),locked)
                    self.memory.apply(p,data)
                if data['tone'] and p is not None and notes:
                    from . import earmatch
                    # Always record a training example against the base renderer. Feedback
                    # from a previously corrected output would bias the following rounds.
                    try:
                        mirror=earmatch.measure(x,s,notes,p) if p.learned is None else None
                        if mirror:
                            data=dict(data,tone=dict(data['tone'],mirror=mirror))
                    except Exception:
                        data=dict(data,reason='本次音色对照失败，已保留基础特征')
                self._store(key,title,x,s,data)
            except Exception as exc:
                self.note='本句未入库 · '+str(exc)[:88]
            finally:
                self.pending-=1
                self.queue.release()
        if not self.queue.acquire(False):
            self.note='个人库忙，已跳过本句。'
            return
        self.pending+=1
        if background:self.writer.submit(work)
        else:work()

    def flush(self):
        if self.pending:self.writer.submit(lambda:None).result()
