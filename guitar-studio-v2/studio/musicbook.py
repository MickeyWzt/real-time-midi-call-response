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
        tones=db.execute("SELECT tone FROM human WHERE rig=? AND tone IS NOT NULL ORDER BY id DESC LIMIT 32",(key,))
        self.memory=Memory(tuple(json.loads(r[0]) for r in styles),tuple(json.loads(r[0]) for r in tones),
                           bool(owner['matching']))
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
                items=[dict(r) for r in db.execute("""SELECT id,title,seconds,stamp,reason,audio IS NOT NULL AS playable
                        FROM human WHERE rig=? ORDER BY id DESC LIMIT 50 OFFSET ?""",(self.owner['id'],page*50))]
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
                key=db.execute("INSERT INTO rigs(player,guitar) VALUES (?,?)",
                          (name(opts.get('player')),name(opts.get('guitar')))).lastrowid
            elif action!='select':
                self.check(key)
                if action=='settings':
                    db.execute("UPDATE rigs SET learning=?,imports=?,keep=?,matching=? WHERE id=?",
                                (opts['learning'] is True,opts['imports'] is True,opts['keep'] is True,
                                 opts.get('matching') is True,key))
                elif action=='forget':
                    db.execute("UPDATE human SET tone=NULL,reason='音色已重置' WHERE rig=?",(key,))
                elif action=='erase':
                    db.execute("DELETE FROM human WHERE id=? AND rig=?",(int(opts['item']),key))
                elif action=='delete':
                    db.execute("DELETE FROM rigs WHERE id=?",(key,))
                    key=0
                else:raise ValueError('无效的个人库操作。')
            if key:self._load(db,key)
            else:self.owner=self.memory=None
            self.note=''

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
            self._load(db,key)
            self.note=message+('音色未更新 · '+row['reason'] if row['reason'] else '已学习这一句')

    def save(self,title,x,s,row=None,*,background=False,locked=False,tone='auto'):
        """Never called from the sound card callback. No renderer/model fitting for continuous jams."""
        if not self.owner or not self.owner['learning']:return
        key=self.owner['id']
        def work():
            try:
                data=row
                if data is None:
                    from .engine import transcribe,infer_profile,full_scale_fraction
                    from .timefeel import feel_from
                    notes=transcribe(x,s,paths=False).notes
                    if not notes:return
                    p=infer_profile(x,s,notes,selection=tone)
                    data=observe(x,s,notes,p,feel_from(notes),full_scale_fraction(x),locked)
                    self.memory.apply(p,data)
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
