/** Which vehicles appear and why. Models are original work; no manufacturer logos are used. */
export const VEHICLES: { k: string; n: [string, string, string]; drive: boolean; trust: 'verified' | 'partial' | 'estimated'; note: string; why: string }[] = [
  { k: 'taxi', n: ['Yellow taxi', 'ብጫ ታክሲ', 'تاكسي أصفر'], drive: true, trust: 'partial', note: 'Saloon, 5 gears', why: 'Yellow Kia Rio saloons with roof racks appear in street photographs; this body is a generic saloon of that size.' },
  { k: 'sedan', n: ['1980s saloon', 'ናይ 1980ታት መኪና', 'سيارة صالون قديمة'], drive: true, trust: 'partial', note: 'Older saloon', why: 'Older saloons are common in photographs from 2006 to 2015.' },
  { k: 'seicento', n: ['Small rear-engined car', 'ንእሽቶ መኪና', 'سيارة صغيرة قديمة'], drive: true, trust: 'verified', note: '4 gears, light', why: 'Fiat 600 used as a learner car, photograph of 31 October 2006 (Hansueli Krapf, CC BY-SA 4.0).' },
  { k: 'beetle', n: ['Beetle', 'ቢትል', 'بيتل'], drive: true, trust: 'verified', note: '4 gears', why: 'Volkswagen Beetles appear in several street photographs.' },
  { k: 'pickup', n: ['Pickup', 'ፒክኣፕ', 'شاحنة صغيرة'], drive: true, trust: 'verified', note: '5 gears', why: 'Hilux-type pickups appear in street photographs.' },
  { k: 'bicycle', n: ['City bicycle', 'ብሽክለታ', 'دراجة'], drive: true, trust: 'verified', note: 'Steel, rack', why: 'Steel city bicycles with racks appear in many street photographs.' },
  { k: 'roadbike', n: ['Racing bicycle', 'ናይ ቅድድም ብሽክለታ', 'دراجة سباق'], drive: true, trust: 'verified', note: 'Fast, light', why: 'Road cycling is widely photographed in Asmara.' },
  { k: 'bus', n: ['Red city bus', 'ቀይሕ ኣውቶቡስ', 'حافلة حمراء'], drive: false, trust: 'partial', note: '', why: 'Red city buses photographed in 2011 (Reinhard Dietrich, CC0) and a later red King Long with route sign 13. This body is not an exact copy of either.' },
  { k: 'coaster', n: ['White minibus', 'ጻዕዳ ሚኒባስ', 'حافلة صغيرة'], drive: false, trust: 'verified', note: '', why: 'White minibuses on fixed streets are described in travel guides and seen in photographs.' },
  { k: 'bluebus', n: ['Blue country bus', 'ሰማያዊ ኣውቶቡስ', 'حافلة زرقاء'], drive: false, trust: 'verified', note: '', why: 'Seen in photographs of the bus station area.' } ];
