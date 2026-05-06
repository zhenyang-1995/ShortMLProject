import struct

with open('D:\\tdx\\T0002\\hq_cache\\base.dbf', 'rb') as f:
    header = f.read(32)
    num_records = struct.unpack('<I', header[4:8])[0]
    header_size = struct.unpack('<H', header[8:10])[0]
    record_size = struct.unpack('<H', header[10:12])[0]
    
    # Read field descriptors
    f.seek(32)
    fields = []
    while True:
        field = f.read(32)
        if field[0] == 0x0D:
            break
        name = field[:11].decode('gbk', errors='ignore').replace('\x00', '').strip()
        type_ = chr(field[11])
        length = field[16]
        fields.append((name, type_, length))
    
    # Find GPDM index
    gpdm_idx = next(i for i, (n, t, l) in enumerate(fields) if n == 'GPDM')
    offset = sum(fields[i][2] for i in range(gpdm_idx)) + 1  # +1 for deleted flag
    
    f.seek(header_size)
    codes = []
    for _ in range(num_records):
        record = f.read(record_size)
        code = record[offset:offset+fields[gpdm_idx][2]].decode('gbk', errors='ignore').strip()
        if code and not code.startswith('8') and not code.startswith('9'):
            codes.append(code)

# Remove duplicates and sort
codes = sorted(set(codes))
print(f'Total unique codes from base.dbf: {len(codes)}')
print(f'Sample: {codes[:10]}')
print(f'300 count: {sum(1 for c in codes if c.startswith("300"))}')
print(f'688 count: {sum(1 for c in codes if c.startswith("688"))}')
print(f'600+ count: {sum(1 for c in codes if c.startswith(("600","601","603","605")))}')
print(f'000+ count: {sum(1 for c in codes if c.startswith(("000","001","002","003")))}')

import json
with open('data/all_stock_codes.json', 'w', encoding='utf-8') as f:
    json.dump(codes, f)
print('Saved to data/all_stock_codes.json')
