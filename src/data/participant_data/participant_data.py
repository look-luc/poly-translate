import subprocess

from datasets import Audio, Dataset


def opus_to_mp3(input_path: str, output_path: str):
    command = [
        "ffmpeg",
        "-i",
        input_path,
        "-vn",
        "-acodec",
        "libmp3lame",
        "-ab",
        "192k",
        "-y",
        output_path,]
    subprocess.run(command, check=True)

# 1. Define your single entry using the path to your local audio file
opus_to_mp3("WhatsApp Audio 2026-11-28 at 01.19.08.opus", "participant.mp3")
data = {
    "audio": ["participant.mp3"],
    "text": ["Ní òwúrọ̀ àná nígbàtí mò ń lọ sí ibi isẹ́, ọlọ́hun mà ló yọ mí o. Sàdédé ni ọkọ̀ ayọ́kẹ́lẹ́ kan lọ kọlù ọ̀kadà tí ó wà ní iwájú mi. Díẹ̀ mà ló kù kí wọ́n gbámi dànù. Ní kété tí mo ma wo ẹ̀gbẹ́ mi báyìí, ni mo ri wípé àti mọ́tò àti ọ̀kadà tí lọ kọlù ògiri ńlá kan o. Eléyìí tí ó padà jẹ́ kí wọ́n pàdánù èmí wọn. Níbi tí mó dúró sí náà ni mo ti ń rò wí pé, tí ó bá jẹ́ pé mọ lọ wà ní orí ọ̀kadà náà ńkán àbí wọ́n lọ gbá mi dànù, ṣé bí èmi náà ṣe ti ma pàdánù èmí mi nìyẹn? Ǹkánkan tí ó wá rójú sí mi ni wípé: Báwo ló ṣe ṣẹlẹ̀? Ṣé a ma ní pé oní mọ́to òún ó rí ọlọ́kadà yen ni? Àbí ọlọ́kadà ló sáré wọ ẹnu mọ́to? Ìbéèrè yìí kò sí èyàn tí ó lè dáhùn ẹ̀ o. Ọlọ́hun mo dúpé èmí mi o, ìwọ l'ọba tí ó fí ìsọ́ è sọ́mi o. O ṣe o."],
    "translation": ["Yesterday morning when I was going to work, it was God that saved me. Suddenly a car collided with a bike in front of me. Immediately I looked at my side, I saw that the car and bike had already hit a big wall. This eventually made them lose their lives. It was where I was standing that I kept thinking, if I were on the bike or if they had hit me, is that how I would have lost my life? One thing that is unclear is: How did it happen? Are we going to say the driver didn't see the bike man? Or was it the bike man that went in front of the car? There is no one that can answer this question. God, I'm grateful for my life, you were the one that saved me. Thank you."]
}

# 2. Create the Hugging Face Dataset object
dataset = Dataset.from_dict(data)

# 3. Cast the 'audio' column to the Audio feature so HF embeds and decodes it properly
dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

# 4. Push to the Hugging Face Hub (creates the repo automatically if it doesn't exist)
dataset.push_to_hub("lookitsluc1/participant_data", private=False)
