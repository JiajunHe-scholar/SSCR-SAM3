#!/usr/bin/env python3
"""Download only the original Google ADE20K checkpoint; never train or alter it."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tarfile
import time
import urllib.request

NAME='deeplabv3_xception_ade20k_train_2018_05_29.tar.gz'
EXPECTED_BYTES=460299576
OBSERVED_ETAG_MD5='2d082afce3a755bfce96df8da283d026'
PINNED_SHA256='519adbefa0604977065b040351146ab460664435649c8c32867a34f17e8e2b9c'
URLS=[
 'https://storage.googleapis.com/download.tensorflow.org/models/'+NAME,
 'https://download.tensorflow.org/models/'+NAME,
 'http://download.tensorflow.org/models/'+NAME,
]

def verify(path):
    md5=hashlib.md5(); sha=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            md5.update(chunk);sha.update(chunk)
    if path.stat().st_size!=EXPECTED_BYTES or md5.hexdigest()!=OBSERVED_ETAG_MD5 or sha.hexdigest()!=PINNED_SHA256:
        raise ValueError('Checkpoint byte count or Google ETag-derived MD5 mismatch; file will not be used.')
    with tarfile.open(path,'r:gz') as tf:
        graphs=[m for m in tf.getmembers() if m.isfile() and Path(m.name).name=='frozen_inference_graph.pb']
        if len(graphs)!=1:raise ValueError('Expected one official frozen inference graph')
    return {'bytes':path.stat().st_size,'sha256':sha.hexdigest(),'md5':md5.hexdigest(),
            'checksum_provenance':'MD5 observed in official Google object ETag; SHA256 locally computed',
            'graph_member':graphs[0].name,'new_training':False}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();dest=a.output.expanduser().resolve();dest.parent.mkdir(parents=True,exist_ok=True)
    source=None
    if not dest.exists():
        partial=dest.with_name(dest.name+'.part')
        errors=[]
        for url in URLS:
            offset=partial.stat().st_size if partial.exists() else 0
            if offset>EXPECTED_BYTES:raise ValueError('Partial file is larger than the official archive')
            if offset==EXPECTED_BYTES:
                verify(partial);os.replace(partial,dest);source='verified_completed_partial';break
            headers={'User-Agent':'Paper-E18-checkpoint/1.0'}
            if offset:headers['Range']=f'bytes={offset}-'
            try:
                request=urllib.request.Request(url,headers=headers)
                with urllib.request.urlopen(request,timeout=45) as response:
                    status=response.status
                    if status==206:
                        expected=f'bytes {offset}-'
                        if not response.headers.get('Content-Range','').startswith(expected):
                            raise ValueError('Incorrect partial response offset')
                        mode='ab'
                    elif status==200:
                        offset=0;mode='wb'
                    else:raise ValueError(f'Unexpected HTTP {status}')
                    downloaded=offset;last=time.monotonic()
                    with partial.open(mode) as stream:
                        while True:
                            chunk=response.read(1024*1024)
                            if not chunk:break
                            downloaded+=len(chunk)
                            if downloaded>EXPECTED_BYTES:raise ValueError('Response exceeds expected checkpoint size')
                            stream.write(chunk)
                            if time.monotonic()-last>5:
                                print(f'DeepLab download {downloaded/1024**2:.1f}/{EXPECTED_BYTES/1024**2:.1f} MiB',flush=True);last=time.monotonic()
                info=verify(partial);os.replace(partial,dest);source=url;break
            except Exception as e:
                errors.append(f'{url}: {type(e).__name__}: {e}')
                print(errors[-1],flush=True)
        if not dest.exists():raise RuntimeError('Official checkpoint download failed. Retry the same command.\n'+'\n'.join(errors))
    info=verify(dest)
    info.update(path=str(dest),source=source or 'existing_verified_cache',official_source_url=URLS[-1],
                model='Google DeepLabv3+ Xception65 ADE20K train',original_author='Google TensorFlow DeepLab authors')
    metadata=dest.with_name(dest.name+'.provenance.json')
    metadata.write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(info,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
