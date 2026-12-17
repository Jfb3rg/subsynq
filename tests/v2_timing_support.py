import math
from aligned_source import kept, source_items
from language_readers import timed_rows


def _stream(text, items):
    spoken=''.join(c for c in text if kept(c,True))
    cursor=0;units=[]
    for item in items:
        word=''.join(c for c in str(item.get('text') or '') if kept(c,True))
        if not word:continue
        if not spoken.startswith(word,cursor):
            raise ValueError('Measured words differ from the specialist source')
        units.append({**item,'lo':cursor,'hi':cursor+len(word)})
        cursor+=len(word)
    if cursor!=len(spoken) or not spoken:
        raise ValueError('Measured stream does not cover the entire source')
    return spoken,units


def support(text, native, v2, duration, existing_alignment=None):
    spoken,a=_stream(text,native);_,b=_stream(text,v2)
    streams=[('native',a),('v2',b)]
    if existing_alignment is not None:
        _,extra=_stream(text,existing_alignment)
        streams.append(('qwen3-forced-aligner',extra))
    common={0}|{w['hi'] for w in a}
    for _,stream in streams[1:]:common &= {0}|{w['hi'] for w in stream}
    boundaries=sorted(common)
    positions=[i for i,c in enumerate(text) if kept(c,True)]
    frontier=[{'end':0.,'cost':0,'items':[]}]
    for lo,hi in zip(boundaries,boundaries[1:]):
        if any(c.isspace() for c in text[positions[lo]:positions[hi-1]+1]):
            raise ValueError('Tokenizers do not share a complete word boundary')
        choices=[]
        for name,stream in streams:
            cost=0 if name=='native' else 1
            group=[w for w in stream if lo<=w['lo'] and w['hi']<=hi]
            if not group or group[0]['lo']!=lo or group[-1]['hi']!=hi:continue
            previous=0.;valid=True
            for w in group:
                start,end=w.get('start'),w.get('end')
                if (isinstance(start,bool) or isinstance(end,bool)
                        or not isinstance(start,(int,float)) or not isinstance(end,(int,float))
                        or not math.isfinite(start) or not math.isfinite(end)
                        or start<previous-.00001 or start<0 or end<start or end>duration+.00001):
                    valid=False;break
                previous=end
            if valid and group[-1]['end']>group[0]['start']:
                choices.append({'text':spoken[lo:hi],'start':group[0]['start'],'end':group[-1]['end'],
                                'timing_from':name,'measured_pieces':group,'cost':cost})
        following=[]
        for choice in choices:
            parents=[p for p in frontier if p['end']<=choice['start']+.00001]
            if parents:
                parent=min(parents,key=lambda p:p['cost'])
                following.append({'end':choice['end'],'cost':parent['cost']+choice['cost'],
                                  'items':parent['items']+[choice]})
        if not following:
            raise ValueError('No complete chronological path through measured native/V2 times at '+repr(spoken[lo:hi]))
        frontier=following
    winner=min(frontier,key=lambda p:p['cost'])
    mapped=source_items(text,winner['items'],include_marks=True)
    reading={'text':text,'items':mapped}
    rows=timed_rows(reading,{'start':0.,'end':duration,'reader':{'id':'original-specialist'},'language':'en'})
    counts={name:sum(w['timing_from']==name for w in winner['items']) for name,_ in streams}
    return {'reading':reading,'measured_choices':winner['items'],'v2_units':counts['v2'],
            'timing_units_by_model':counts,
            'validated_rows':rows,'word_approval':False}
