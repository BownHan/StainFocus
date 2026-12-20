from inference import encode, parse, Image, io, MODEL
import math

def check():
    im=Image.new('RGB',(384,256),'blue')
    im.paste((242,30,0),(0,0,384,36))
    im.info["exif"]=b"private"
    clean=Image.open(io.BytesIO(encode(im,"Private")))
    assert clean.size==(384,220) and not clean.getexif() and clean.getpixel((0,0))[0]<10
    def score(positive, choices):
        candidates=[dict(token=k,logprob=math.log(p)) for k,p in choices]
        return parse(dict(model=MODEL,usage=dict(prompt_tokens=100,completion_tokens=2,prompt_tokens_details=dict(image_tokens=80)),
                 choices=[dict(finish_reason="stop",message=dict(content=" A"),logprobs=dict(content=[
                        dict(token=" A",top_logprobs=candidates)]))]),positive)
    x=[(" A",.5),("A",.2),("B",.2),("AB",.1)]
    assert math.isclose(score("A",x)["score"],7/9)
    assert math.isclose(score("B",x)["score"],2/9)
    assert not score("A",x[:2])["both"]
    print("PASS crop, metadata, A/B whitespace variants, reversed key, truncation")

if __name__=="__main__":
    check()
